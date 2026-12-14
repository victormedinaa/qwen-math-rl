# Third-party data

## `mgsm_es.tsv`

- Title: MGSM (Multilingual Grade School Math), Spanish split.
- Authors: Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das and Jason Wei. Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057.
- Source: https://github.com/google-research/url-nlp/blob/4b1e7a43efb517abadd16041e8b47f3be975c76e/mgsm/mgsm_es.tsv, the last commit that changed the file. The file is byte-identical at `main` (commit 452a21ad3dae5668c06ceeac21ff073e1e40f9be).
- SHA-256: `5bd27ebdf00140cec845c5298dc17715f5cd57d8edda6df1976db40bf3f0750a`, checked by `qwen_math_rl.mgsm.load_mgsm_es` on every load.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. The licence file `mgsm/LICENSE` was added to the upstream repository in commit 31c27334176c76cbc3fc44023d7104529abd84ab (2024-05-20) and is present at `main`; it does not exist at the pinned data commit, so the licence is the one the upstream repository states now.
- Changes: none. The file is committed exactly as published. `uv run download-mgsm-es` fetches it again from the pinned commit and refuses a copy whose SHA-256 differs.

MGSM translates the 250 GSM8K test problems (Cobbe, K. et al. (2021), arXiv:2110.14168).
