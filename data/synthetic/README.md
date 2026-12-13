# Synthetic job-posting examples

`job_postings.csv` is generated locally by `python -m src.generate_synthetic --per-class 800`.

- 1,600 fictional examples: 800 labelled fake and 800 labelled legitimate.
- The fake examples cover upfront fees, identity harvesting, fake checks, money-mule requests, unrealistic pay, off-platform pressure, credential phishing, and vague preselection.
- The legitimate examples cover transparent hiring, clear requirements, published compensation, and normal remote-work arrangements.
- Examples are generated from deterministic templates and variations. They are not real postings, not independently verified, and may contain simplistic signals.
- Use only as supplemental training data. `src.tune` splits EMSCAD first, filters exact text overlap with all EMSCAD rows, and adds a balanced capped sample to the training partition only. Validation and test stay EMSCAD-only.
- Treat held-out real-data evaluation as the primary evidence. Synthetic data can improve coverage but can also create artifacts or reduce performance.

