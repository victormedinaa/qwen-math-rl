# Math-Verify 0.9.0: reproductions

Three behaviours of Math-Verify that shaped the verifier in this repository, each with a self-contained script and the output I observed. They are written so they can be filed upstream as they are.

Environment for every script:

- `math-verify[antlr4-13-2]==0.9.0` (the version in `uv.lock`), with antlr4-python3-runtime 4.13.2, latex2sympy2-extended 1.11.0, sympy 1.14.0
- CPython 3.12.3, Linux x86_64
- Run as `uv run python -I script.py` from the repository root

## 1. A timeout is returned as `False`

`verify` and `parse` bound their work with `signal.alarm` (`math_verify/utils.py`, `timeout`). When the alarm fires inside `verify`, the comparison logs `Timeout during comparison` and returns `False`, the same value as a wrong answer.

```python
import logging
import time

from math_verify import parse, verify

logging.basicConfig(level=logging.WARNING)

gold = parse("$18$")
wrong = parse("$19$")
heavy = parse("$5^{5^{5^{5^5}}}$")
print("parsed heavy:", heavy)

print("wrong answer:", verify(gold, wrong))
start = time.perf_counter()
result = verify(gold, heavy, timeout_seconds=1)
print("heavy answer:", result, type(result).__name__, f"{time.perf_counter() - start:.1f} s")
```

Standard output:

```
parsed heavy: [5**(5**(5**(5**5))), '5^{5^{5^{5^5}}}']
wrong answer: False
heavy answer: False bool 1.0 s
```

Standard error:

```
WARNING:math_verify.grader:Timeout during comparison
```

The same alarm cannot be set outside the main thread:

```python
from concurrent.futures import ThreadPoolExecutor

from math_verify import parse, verify


def check() -> bool:
    return verify(parse("$18$"), parse("$18$"))


with ThreadPoolExecutor(max_workers=1) as pool:
    try:
        print(pool.submit(check).result())
    except ValueError as error:
        print("ValueError:", error)
```

```
ValueError: Math-Verify 'parse' function doesn't support threaded environment due to usage of signal.alarm() in timeout mechanism. If you need to run in multithreaded environment it's recommended to set the parsing_timeout=None, which will run without timeout (and signal handling). In this case you need to handle the timeouting yourself.
```

## 2. Floats are compared after rounding to 6 decimals

`verify` has `float_rounding: int = 6` (`math_verify/grader.py`).

```python
from math_verify import parse, verify

pairs = [
    ("0.3333333", "0.333333"),
    ("2.5", "2.4999996"),
    ("1.0", "1.0000001"),
    ("1", "1.0000001"),
]
for gold, target in pairs:
    print(gold, target, verify(parse(f"${gold}$"), parse(f"${target}$")))
```

```
0.3333333 0.333333 True
2.5 2.4999996 True
1.0 1.0000001 True
1 1.0000001 False
```

The last two lines differ only in whether the gold is written as `1.0` or `1`.

## 3. Extraction from an `<answer>` tag

With the default extraction configuration, `parse` applied to a response that uses `<answer>` tags behaves as follows.

```python
from math_verify import parse

responses = [
    "<answer>\n18\n</answer>",
    "<answer>18</answer>",
    "<answer> 18</answer>",
    "<answer>\n18 or 17\n</answer>",
    "<result>\n18 or 17\n</result>",
    "<answer>\n17 then 18\n</answer>",
]
for response in responses:
    print(repr(response), parse(response))
```

```
'<answer>\n18\n</answer>' [18, '18']
'<answer>18</answer>' []
'<answer> 18</answer>' [18, '18']
'<answer>\n18 or 17\n</answer>' [18, '18']
'<result>\n18 or 17\n</result>' [17, '17']
'<answer>\n17 then 18\n</answer>' [17, '17']
```

A digit directly after `<answer>` is not extracted; one space before it is enough. Inside `<answer>` the first number is returned, inside `<result>` the last, so the word `answer` in the tag name changes which number is extracted.

## How this repository handles them

- Timeouts: every check runs in a child process that is killed after `reward.timeout_seconds`; a kill is reported as a timeout and counted (`src/qwen_math_rl/equivalence.py`).
- Rounding: plain-number answers to numeric golds are compared as exact `Decimal` values and never reach Math-Verify.
- Extraction: the answer is taken from the tags by this repository's own code and handed to Math-Verify wrapped in `$...$`.
