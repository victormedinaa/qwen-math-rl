Correctness false-negative rate on unambiguous correct answers:

| format | n correct | FN exact-match | FN last-number | FN math-verify | FN trl-accuracy | FN policy | FN lenient (diagnostic) | FN policy-en-only | n ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 12 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| thousands_dot | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 12 |
| decimal_comma | 6 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 6 |
| dot_and_comma | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0 |
| space_ascii | 12 | 1.00 | 1.00 | 0.50 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| space_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| space_narrow_nbsp | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| percent | 24 | 1.00 | 0.25 | 0.00 | 1.00 | 0.00 | 0.00 | 0.50 | 0 |
| mil | 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0 |

Ambiguous cases (not errors), share paid:

| format | n ambiguous | paid exact-match | paid last-number | paid math-verify | paid trl-accuracy | paid policy | paid lenient (diagnostic) | paid policy-en-only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thousands_dot | 12 | 0.00 | 0.50 | 0.50 | 0.00 | 1.00 | 1.00 | 0.50 |
| decimal_comma | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
