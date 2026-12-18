from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Dict, List, Set, Tuple

FACE_MAP: Dict[str, str] = {
    "right": "R",
    "left": "L",
    "up": "U",
    "top": "U",
    "down": "D",
    "bottom": "D",
    "front": "F",
    "back": "B",
}

MODIFIERS: Dict[str, str] = {
    # Counter-clockwise (')
    "prime": "'",
    "crime": "'",
    "pry": "'",
    "pri": "'",
    "time": "'",
    "inverse": "'",
    "reverse": "'",
    "counter": "'",
    "counterclockwise": "'",
    "anticlockwise": "'",
    "anti": "'",
    # 180-degree (2)
    "two": "2",
    "to": "2",
    "too": "2",
    "tu": "2",
    "twice": "2",
    "double": "2",
    "half": "2",
    "180": "2",
    "2": "2",
}

# Filler words allowed between a negation word and the negated face/command
NEGATION_FILLERS: Set[str] = {
    "rotate", "turn", "move", "spin", "twist", "do", "the", "a", "face", "side", "cube", "please"
}

NEGATION_WORDS: Set[str] = {
    "no", "not", "dont", "never", "cancel", "skip"
}

# Multi-word negation phrases (e.g., "do not")
NEGATION_PHRASES: Set[Tuple[str, ...]] = {
    ("do", "not"),
    ("please", "dont"),
}

# Connectors allowed between a face word and its direction/count modifier
MOVE_CONNECTORS: Set[str] = {"for", "a", "the", "by", "of"}

CONTROL_COMMANDS: Dict[str, str] = {
    # Scramble
    "scramble": "SCRAMBLE",
    "scrambled": "SCRAMBLE",
    "scrambler": "SCRAMBLE",
    "scram": "SCRAMBLE",
    "ramble": "SCRAMBLE",
    "shamble": "SCRAMBLE",
    "shuffle": "SCRAMBLE",
    "shuffled": "SCRAMBLE",
    "mix": "SCRAMBLE",
    # Reset cube + timer & Undo
    "reset": "RESET",
    "solve": "RESET",
    "undo": "UNDO",
    # Stop timer
    "stop": "STOP_TIMER",
    "stopped": "STOP_TIMER",
    "stopping": "STOP_TIMER",
    "done": "STOP_TIMER",
    "dun": "STOP_TIMER",
    "don": "STOP_TIMER",
    "dawn": "STOP_TIMER",
    "finish": "STOP_TIMER",
    "finished": "STOP_TIMER",
    "complete": "STOP_TIMER",
    "completed": "STOP_TIMER",
    # Reset timer (back to 00:00.00)
    "zero": "RESET_TIMER",
    "0": "RESET_TIMER",
}

PHRASE_COMMANDS: Dict[Tuple[str, ...], str] = {
    # Reset timer phrases (including common ASR mishearings like "reset time" / "re set timer")
    ("reset", "timer"): "RESET_TIMER",
    ("reset", "time"): "RESET_TIMER",
    ("reset", "the", "timer"): "RESET_TIMER",
    ("reset", "the", "time"): "RESET_TIMER",
    ("reset", "my", "timer"): "RESET_TIMER",
    ("re", "set", "timer"): "RESET_TIMER",
    ("re", "set", "time"): "RESET_TIMER",
    ("timer", "reset"): "RESET_TIMER",
    ("time", "reset"): "RESET_TIMER",
    ("clear", "timer"): "RESET_TIMER",
    ("clear", "the", "timer"): "RESET_TIMER",
    ("restart", "timer"): "RESET_TIMER",
    ("restart", "the", "timer"): "RESET_TIMER",
    ("reset", "to", "zero"): "RESET_TIMER",
    ("reset", "two", "zero"): "RESET_TIMER",
    ("reset", "too", "zero"): "RESET_TIMER",
    ("reset", "to", "0"): "RESET_TIMER",
    ("back", "to", "zero"): "RESET_TIMER",
    ("back", "two", "zero"): "RESET_TIMER",
    ("back", "too", "zero"): "RESET_TIMER",
    ("back", "tu", "zero"): "RESET_TIMER",
    ("back", "2", "zero"): "RESET_TIMER",
    ("back", "to", "0"): "RESET_TIMER",
    ("back", "2", "0"): "RESET_TIMER",
    ("back", "two", "0"): "RESET_TIMER",
    ("back", "zero"): "RESET_TIMER",
    ("back", "0"): "RESET_TIMER",
    ("set", "to", "zero"): "RESET_TIMER",
    ("go", "to", "zero"): "RESET_TIMER",
    ("return", "to", "zero"): "RESET_TIMER",
    # Explicit stop timer phrases
    ("stop", "timer"): "STOP_TIMER",
    ("stop", "time"): "STOP_TIMER",
    ("stop", "the", "timer"): "STOP_TIMER",
    ("stopped", "timer"): "STOP_TIMER",
    # Explicit cube reset phrases
    ("reset", "cube"): "RESET",
    ("reset", "the", "cube"): "RESET",
}

MAX_PHRASE_LEN = max(len(p) for p in PHRASE_COMMANDS)
PHRASE_PREFIXES: Set[Tuple[str, ...]] = set()
for _phrase in PHRASE_COMMANDS:
    for _k in range(1, len(_phrase)):
        PHRASE_PREFIXES.add(_phrase[:_k])


def normalize_words(text: str) -> List[str]:
    # Keep contractions like "don't" as "dont" so they stay a single negation token
    s = text.lower().replace("\u2019", "'")
    s = re.sub(r"\bdon't\b", "dont", s)
    s = re.sub(r"\bcan't\b", "cant", s)
    s = re.sub(r"\bwon't\b", "wont", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def _consume_move(words: List[str], start: int) -> Tuple[List[str], int]:
    """
    Starting at a FACE_MAP token words[start], consume optional direction/count
    modifiers (e.g., "clockwise", "counter clockwise", "prime", "twice",
    "for half a turn", "clockwise three times") and return (move_list, next_index).
    """
    face = FACE_MAP[words[start]]
    i = start + 1
    n = len(words)

    direction = ""   # "" (CW) or "'" (CCW)
    repeat = 1       # 1, 2 (half/twice/two), or 3 (three times)

    while i < n:
        w = words[i]

        # Stop immediately if a new face, control command, or negation begins
        if w in FACE_MAP or w in CONTROL_COMMANDS or w in NEGATION_WORDS:
            break
        if i + 1 < n and (w, words[i + 1]) in NEGATION_PHRASES:
            break

        # "counter clockwise" / "anti clockwise"
        if w in ("counter", "anti") and i + 1 < n and words[i + 1] == "clockwise":
            direction = "'"
            i += 2
            continue

        # "clockwise"
        if w == "clockwise":
            i += 1
            continue

        # "three times" / "3 times"
        if w in ("three", "3") and i + 1 < n and words[i + 1] in ("time", "times"):
            repeat = 3
            i += 2
            continue

        # "two times" / "2 times"
        if w in ("two", "2") and i + 1 < n and words[i + 1] in ("time", "times"):
            repeat = 2
            i += 2
            continue

        # "for half a turn" / "half a turn" / "half turn"
        if w == "half":
            repeat = 2
            i += 1
            if i < n and words[i] == "a":
                i += 1
            if i < n and words[i] in ("turn", "turns", "rotation"):
                i += 1
            continue

        # Standard single-word modifiers (prime, crime, two, to, twice, double, counter, etc.)
        if w in MODIFIERS:
            mod = MODIFIERS[w]
            if mod == "'":
                direction = "'"
            elif mod == "2":
                repeat = 2
            i += 1
            continue

        # Connectors like "for", "a" ONLY if followed by a valid modifier
        if w in MOVE_CONNECTORS and i + 1 < n:
            nxt = words[i + 1]
            if nxt in ("half", "double", "twice", "two", "three", "2", "3", "counter", "anti", "clockwise"):
                i += 1
                continue

        break

    if repeat == 2:
        moves = [face + "2"]
    elif repeat == 3:
        base_move = face + direction
        moves = [base_move, base_move, base_move]
    else:
        moves = [face + direction]

    return moves, i


def parse_tokens(words: List[str]) -> Tuple[List[str], List[str]]:
    """Parse normalized words into Rubik's moves and control commands, honoring negations."""
    moves: List[str] = []
    commands: List[str] = []
    i = 0
    n = len(words)
    negate_next = False

    while i < n:
        # 1. Check multi-word negation phrases ("do not")
        if i + 1 < n and (words[i], words[i + 1]) in NEGATION_PHRASES:
            negate_next = True
            i += 2
            continue

        w = words[i]

        # 2. Single-word negation ("no", "not", "dont", "never", "cancel", "skip")
        if w in NEGATION_WORDS:
            negate_next = True
            i += 1
            continue

        # 3. Check multi-word phrase commands first (longest match wins)
        matched_len = 0
        matched_cmd = None
        for length in range(min(MAX_PHRASE_LEN, n - i), 1, -1):
            candidate = tuple(words[i : i + length])
            if candidate in PHRASE_COMMANDS:
                matched_cmd = PHRASE_COMMANDS[candidate]
                matched_len = length
                break
        if matched_len and matched_cmd:
            if negate_next:
                negate_next = False
            else:
                commands.append(matched_cmd)
            i += matched_len
            continue

        # 4. Single-word control commands
        if w in CONTROL_COMMANDS:
            if negate_next:
                negate_next = False
            else:
                commands.append(CONTROL_COMMANDS[w])
            i += 1
            continue

        # 5. Face moves (+ optional natural or short modifiers)
        if w in FACE_MAP:
            parsed_moves, next_i = _consume_move(words, i)
            if negate_next:
                negate_next = False
            else:
                moves.extend(parsed_moves)
            i = next_i
            continue

        # 6. Filler words keep negation alive; other words clear dangling negation
        if negate_next and w not in NEGATION_FILLERS:
            negate_next = False

        i += 1

    return moves, commands


@dataclass
class IncrementalCommandParser:
    """
    Tracks emitted moves/commands within a single live utterance so commands
    trigger in real time without duplicating already-executed words.

    During partial results (is_final=False), the very last word is ALWAYS held
    back because BPE tokens may still be appending characters to it
    (e.g., "don" -> "done", "sto" -> "stop", "res" -> "reset", "tim" -> "timer").
    """
    emitted_word_count: int = 0

    def reset(self) -> None:
        self.emitted_word_count = 0

    def _extend_for_negation(self, words: List[str], start_idx: int) -> int:
        k = start_idx - 1
        while k >= 0 and words[k] in NEGATION_FILLERS:
            k -= 1
        if k >= 1 and (words[k - 1], words[k]) in NEGATION_PHRASES:
            return k - 1
        if k >= 0 and words[k] in NEGATION_WORDS:
            return k
        return start_idx

    def _holdback_len(self, stable_words: List[str]) -> int:
        """Compute how many trailing words of the completed prefix must still wait."""
        if not stable_words:
            return 0
        n = len(stable_words)

        # 1. Dangling negation at the tail (e.g. "no", "dont rotate", "do not turn")
        idx = n - 1
        while idx >= 0 and stable_words[idx] in NEGATION_FILLERS:
            idx -= 1
        if idx >= 1 and (stable_words[idx - 1], stable_words[idx]) in NEGATION_PHRASES:
            return n - (idx - 1)
        if idx >= 0 and stable_words[idx] in NEGATION_WORDS:
            return n - idx
        if stable_words[-1] == "do":
            return 1

        # 2. Complete phrase command at tail -> safe to emit immediately
        for m in range(min(MAX_PHRASE_LEN, n), 1, -1):
            if tuple(stable_words[-m:]) in PHRASE_COMMANDS:
                return 0

        # 3. Incomplete phrase prefix at tail (e.g. "back to", "reset", "stop")
        max_k = min(MAX_PHRASE_LEN - 1, n)
        for k in range(max_k, 0, -1):
            if tuple(stable_words[-k:]) in PHRASE_PREFIXES:
                start_idx = self._extend_for_negation(stable_words, n - k)
                return n - start_idx

        # 4. Incomplete face + modifier expression at tail
        tail_mod_tokens = (
            set(MODIFIERS.keys())
            | MOVE_CONNECTORS
            | {"clockwise", "three", "3", "time", "times", "turn", "turns", "rotation"}
        )
        j = n - 1
        while j >= 0 and stable_words[j] in tail_mod_tokens:
            j -= 1
        if j >= 0 and stable_words[j] in FACE_MAP:
            tail = stable_words[j:]
            last = tail[-1]
            if (
                len(tail) == 1
                or last in ("clockwise", "counter", "anti", "half", "three", "3")
                or last in MOVE_CONNECTORS
            ):
                start_idx = self._extend_for_negation(stable_words, j)
                return n - start_idx

        return 0

    def feed(self, text: str, is_final: bool = False) -> Tuple[List[str], List[str]]:
        words = normalize_words(text)
        if len(words) <= self.emitted_word_count:
            if is_final:
                self.reset()
            return [], []

        if is_final:
            safe_end = len(words)
        else:
            # Always hold back the currently-decoding final word (words[-1])
            # so partial BPE subwords ("don", "sto", "res", "tim") are never
            # prematurely consumed before the full word completes.
            stable_count = len(words) - 1
            if stable_count <= self.emitted_word_count:
                return [], []
            pending_stable = words[self.emitted_word_count:stable_count]
            hold = self._holdback_len(pending_stable)
            safe_end = stable_count - hold

        if safe_end <= self.emitted_word_count:
            return [], []

        chunk = words[self.emitted_word_count:safe_end]
        moves, commands = parse_tokens(chunk)
        self.emitted_word_count = safe_end

        if is_final:
            self.reset()

        return moves, commands