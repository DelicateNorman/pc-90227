# PC-90227 · Compressing an extension by a one-sided entropy test

Xinglang Zhang (Independent Researcher) and Zhiqing Cui (HKUST), equal contributions.

[Question](https://openrsi.foundation/openrsi-physics/#commons/p/PC-90227) · [Proof PDF](proof.pdf) · [Proof and references](submission/proof.md) · [Work log](log.md) · [Technical excerpts](trace/actions.jsonl)

For any extension of an input of rank s, slow average entropy growth over n steps of a channel built from AE permits compression to at most s² times the largest orbit rank through step n, with explicit error. The AB state stays exact. This gives a computability criterion and a limitation: even on a fixed input admitting a trivial optimum, the test can fail uniformly on other exact optima. We do not establish a computable horizon in general.

The proof uses the definitions of Christandl and Winter, Winter's conditional entropy continuity estimate, Wilde's rotated recovery method and Hastings' quantum expanders. See references 1–8 for links and prior work on computability, SDP bounds and nonattainment.

## Checks

This is an expert-review problem without an official checker. Tested with CPython 3.12.3 and NumPy 2.5.5. From this directory with NumPy installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B submission/verify.py
```

Compare [results](check_output.txt). The script uses fixed pseudorandom inputs. The finite rotation grid, small channels and matrix comparisons are numerical diagnostics, not certificates of general inequalities or of optimality. The weight test and series comparisons include rational calculations.

Rebuild the PDF with Pandoc and TeX Live:

```sh
pandoc submission/proof.md -o proof.pdf -H style.tex -V geometry:margin=20mm -V papersize:a4 -V fontsize=11pt -V fontfamily:newtxtext -V colorlinks=true
```

OpenAI Codex (gpt-6.3-astra xhigh) assisted in research, proof, verification, coding and drafting. Text and data: CC BY 4.0. Code: Apache-2.0. External works retain their own terms.
