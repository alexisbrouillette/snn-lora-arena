"""Learning-progress scheduler for the Phase A idle loop.

Tracks rolling per-topic NLL, stays on topics whose NLL is falling, rotates
away from flat topics (low = mastered, high = stuck), revisits visited topics
with a small epsilon probability, and never stalls (LRU fallback).
"""
from __future__ import annotations

import random


class LearningProgressScheduler:
    def __init__(self, topics, window=10, epsilon=0.12, seed=0,
                 low_threshold=1.0, high_threshold=3.0, flat_delta=0.2):
        self.topics = list(topics)
        self.window = int(window)
        self.epsilon = float(epsilon)
        self.seed = seed
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.flat_delta = float(flat_delta)
        self.history = {topic: [] for topic in self.topics}
        self.rng = random.Random(seed)
        self.step = 0
        self.step_counter = 0
        self.last_used = {}

    def record(self, topic, nll):
        self.history.setdefault(topic, []).append(float(nll))

    def rolling(self, topic):
        values = self.history.get(topic, [])
        if self.window and self.window > 0:
            return list(values[-self.window:])
        return list(values)

    def rolling_mean(self, topic):
        values = self.rolling(topic)
        if not values:
            return None
        return sum(values) / len(values)

    def trend_delta(self, topic):
        values = self.rolling(topic)
        if len(values) < 4:
            return None
        half = len(values) // 2
        first = values[:half]
        second = values[-half:]
        return (sum(second) / len(second)) - (sum(first) / len(first))

    def classify(self, topic):
        values = self.rolling(topic)
        if len(values) < 4:
            return "unknown"
        delta = self.trend_delta(topic)
        if delta is not None and delta < -self.flat_delta:
            return "falling"
        if delta is not None and delta > self.flat_delta:
            return "rising"
        mean = self.rolling_mean(topic)
        if mean is not None and mean <= self.low_threshold:
            return "low_flat"
        if mean is not None and mean >= self.high_threshold:
            return "high_flat"
        return "flat"

    def summary(self):
        ordered = [t for t in self.topics if t in self.history]
        ordered += sorted(t for t in self.history if t not in self.topics)
        out = {}
        for topic in ordered:
            out[topic] = {
                "count": len(self.history.get(topic, [])),
                "rolling_mean": self.rolling_mean(topic),
                "delta": self.trend_delta(topic),
                "class": self.classify(topic),
            }
        return out

    def _registry_order(self, candidates):
        index = {topic: i for i, topic in enumerate(self.topics)}
        return sorted(candidates, key=lambda t: index.get(t, len(index)))

    def _mark(self, topic):
        self.step += 1
        self.step_counter = self.step
        self.last_used[topic] = self.step
        return topic

    def _lru(self, candidates):
        index = {topic: i for i, topic in enumerate(self.topics)}
        return min(candidates,
                   key=lambda t: (self.last_used.get(t, 0), index.get(t, len(index))))

    def choose(self):
        if not self.topics:
            return None
        visited = self._registry_order(
            [t for t in self.topics if self.history.get(t)])
        if visited and self.rng.random() < self.epsilon:
            return self._mark(self.rng.choice(visited))
        unexplored = [t for t in self.topics
                      if not self.history.get(t) and t not in self.last_used]
        if unexplored:
            return self._mark(unexplored[0])
        classes = {t: self.classify(t) for t in self.topics}
        falling = [t for t in self.topics if classes[t] == "falling"]
        if falling:
            best = min(falling, key=lambda t: (self.trend_delta(t), self.topics.index(t)))
            return self._mark(best)
        rising_flat = [t for t in self.topics if classes[t] in ("rising", "flat")]
        if rising_flat:
            return self._mark(self._lru(rising_flat))
        return self._mark(self._lru(list(self.topics)))


class ConceptScheduler:
    """Round-4 concept-level scheduler: picks (topic, function) per cycle.

    Learning progress is tracked per (topic, function): valid originals feed
    a rolling NLL history whose trend (second-half minus first-half mean)
    breaks ties. Functions at the buffer cap for their (function, 'original')
    concept are skipped while any other function remains. Zero-coverage
    functions are favoured: a function attempted once without coverage is
    retried before fresh functions, and one failed twice is deprioritised
    until everything else has been tried. Topics with a smaller fraction of
    their public functions covered go first, then least-visited topics.
    """

    def __init__(self, topics, functions_by_topic, seed=0, window=10):
        self.topics = list(topics)
        self.functions_by_topic = {t: list(functions_by_topic.get(t, []))
                                   for t in self.topics}
        self.window = int(window)
        self.rng = random.Random(seed)
        self.history = {}
        self.coverage = {}
        self.attempts = {}
        self.topic_visits = {t: 0 for t in self.topics}
        self.buffer_concepts = {}
        self.last_used = {}
        self.step = 0

    @staticmethod
    def _pair(topic, function):
        return (topic, function)

    def record(self, topic, function, nll=None):
        """A valid snippet called `function`: bump coverage, keep NLL history."""
        pair = self._pair(topic, function)
        self.coverage[pair] = self.coverage.get(pair, 0) + 1
        if nll is not None:
            self.history.setdefault(pair, []).append(float(nll))

    def note_attempt(self, topic, function):
        pair = self._pair(topic, function)
        self.attempts[pair] = self.attempts.get(pair, 0) + 1
        self.topic_visits[topic] = self.topic_visits.get(topic, 0) + 1
        self.step += 1
        self.last_used[pair] = self.step

    def record_buffer(self, function, kind):
        key = (function, kind or "original")
        self.buffer_concepts[key] = self.buffer_concepts.get(key, 0) + 1

    def func_buffer_count(self, function):
        return sum(v for (fn, _k), v in self.buffer_concepts.items() if fn == function)

    def capped(self, pair):
        return self.func_buffer_count(pair[1]) >= 3

    def trend_delta(self, pair):
        values = list(self.history.get(pair, []))
        if self.window and self.window > 0:
            values = values[-self.window:]
        if len(values) < 4:
            return None
        half = len(values) // 2
        first = values[:half]
        second = values[-half:]
        return (sum(second) / len(second)) - (sum(first) / len(first))

    def topic_fraction(self, topic):
        funcs = self.functions_by_topic.get(topic, [])
        if not funcs:
            return 1.0
        covered = sum(1 for f in funcs if self.coverage.get((topic, f), 0) > 0)
        return covered / len(funcs)

    def _tier(self, pair):
        cov = self.coverage.get(pair, 0)
        att = self.attempts.get(pair, 0)
        if cov == 0 and att == 1:
            return 0  # failed once: retry before fresh functions
        if cov == 0 and att == 0:
            return 1  # fresh, zero coverage
        if cov == 0:
            return 2  # failed at least twice: deprioritised
        return 3  # covered at least once

    def choose(self):
        pairs = [(t, f) for t in self.topics
                 for f in self.functions_by_topic.get(t, [])]
        if not pairs:
            return (self.topics[0] if self.topics else None, None)
        avail = [p for p in pairs if not self.capped(p)] or pairs
        topic_index = {t: i for i, t in enumerate(self.topics)}

        def key(pair):
            topic, func = pair
            trend = self.trend_delta(pair)
            return (
                self._tier(pair),
                self.topic_fraction(topic),
                self.topic_visits.get(topic, 0),
                self.coverage.get(pair, 0),
                self.attempts.get(pair, 0),
                trend if trend is not None else 0.0,
                self.last_used.get(pair, 0),
                topic_index.get(topic, 0),
                self.functions_by_topic[topic].index(func),
            )

        best = min(avail, key=key)
        self.note_attempt(*best)
        return best

    def summary(self):
        out = {}
        for topic in self.topics:
            funcs = self.functions_by_topic.get(topic, [])
            explored = [f for f in funcs if self.coverage.get((topic, f), 0) > 0]
            out[topic] = {
                "total": len(funcs),
                "explored": len(explored),
                "explored_functions": explored,
                "fraction": (len(explored) / len(funcs)) if funcs else 0.0,
                "visits": self.topic_visits.get(topic, 0),
            }
        return out
