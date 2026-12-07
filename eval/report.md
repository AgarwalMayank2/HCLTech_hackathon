# Evaluation report

Generated 2026-12-07T15:02:10 on the synthetic evaluation corpus (`eval/corpus`, 9 documents / 44 chunks, isolated instance) with `Qwen/Qwen3-Embedding-0.6B` (st) + `qwen3-4b` (vllm).

## Summary

| Metric | Value |
|---|---|
| Questions | 24 |
| Overall accuracy (all checks passed) | 1.0 |
| Retrieval hit@k / recall@k / MRR (n=19) | 1.0 / 1.0 / 1.0 |
| Retrieval precision@k | 0.202 |
| Citation precision / recall (n=19) | 0.947 / 1.0 |
| Grounded-answer accuracy (answerable questions) | 1.0 |
| Different answers across versions/documents surfaced (n=8) | 1.0 (by the model: 7, by a verbatim fallback only: 1) |
| Claim groundedness (claims passing verifier) | 0.941 (32 kept, 2 dropped) |
| Abstention precision / recall / F1 | 1.0 / 1.0 / 1.0 |
| False-abstention rate (answerable) | 0.0 |
| Latency p50 / p95 (ms) | 3461 / 7095 |

Accuracy by category: clarification 1/1, comparison 2/2, conflict 1/1, direct 9/9, unanswerable 5/5, unknown_version 1/1, version 5/5

## Per-question results

| ID | Question | Status | Correct | Answer (truncated) | Citations |
|---|---|---|---|---|---|
| D01 | When must travel expense claims be submitted? | answered | ✅ | Travel expense claims must be submitted within 15 days of trip completion. [S1] Travel expense claims submitted after 15 days require a written justification and approval by the department head. [S1]  What each document / version says: - deadline:     Travel a… | Travel and Expense Policy v2.0 §4 Expense Claims, clauses 4.1–4.3; Travel and Expense Policy v1.0 §4 Expense Claims, clauses 4.1–4.3, p.2 |
| D02 | What is the per diem for international travel? | answered | ✅ | The per diem for international travel is USD 85. [S1] The per diem for international travel was previously USD 75 in the superseded version. [S2]  What each document / version says: - per diem for international travel:     Travel and Expense Policy v2.0 (curre… | Travel and Expense Policy v2.0 §5 Per Diem, clause 5.1; Travel and Expense Policy v1.0 §5 Per Diem, clause 5.1, p.2 |
| D03 | How many days per week can I work remotely? | answered | ✅ | Eligible employees may work remotely for up to 3 days per week with line manager approval. [S1] Working remotely from another country requires prior approval from HR and Legal and is limited to 20 working days per calendar year. [S2] | Remote Work Policy v1.2 §2 Working Arrangements, clauses 2.1–2.2; Remote Work Policy v1.2 §5 International Remote Work, clause 5.1 |
| D04 | What is the minimum password length? | answered | ✅ | The minimum password length is 14 characters. [S1] | Information Security Policy v3.0 §2 Passwords and Authentication, clauses 2.1–2.4, p.1 |
| D05 | How quickly do I need to report a lost or stolen company laptop? | answered | ✅ | You need to report a lost or stolen company laptop within 4 hours. [S1] | Information Security Policy v3.0 §4 Incident Reporting, clauses 4.1–4.2, p.2 |
| D06 | How much is the home office stipend for remote workers? | answered | ✅ | The home office stipend for remote workers is USD 300. [S1] | Remote Work Policy v1.2 §3 Equipment, clauses 3.1–3.2 |
| D07 | How many quotes do I need for a purchase of USD 20,000? | answered | ✅ | A purchase of USD 20,000 requires three competitive quotes. [S1] | Procurement Policy v2.1 §1 Purchasing Thresholds, clauses 1.1–1.3, p.1 |
| D08 | What is the hotel limit per night in London? | answered | ✅ | The hotel limit per night in London is USD 260 per night. [S1, S2]  What each document / version says: - hotel limit per night in London:     Travel and Expense Policy v2.0 (current): USD 200 per night in high-cost cities, including London, but USD 260 per nig… | Travel and Expense Policy v2.0 §3 Booking and Approval, clauses 3.1–3.3; Travel and Expense Policy v2.0 §7 Annex A High-Cost Cities, clause 7.1; Travel and Expense Policy v1.0 §3 Booking and Approval, clauses 3.1–3.3, p. |
| D09 | Is multi-factor authentication required for VPN access? | answered | ✅ | Multi-factor authentication (MFA) is mandatory for VPN access. [S1] | Information Security Policy v3.0 §2 Passwords and Authentication, clauses 2.1–2.4, p.1 |
| D10 | How long must financial records be retained? | answered | ✅ | Financial records must be retained for 7 years [S1, S2] Email must be retained for 3 years [S1] [Source status: draft] Email must be retained for 2 years [S2] [Source status: draft] CCTV footage must be retained for 30 days [S2]  What each document / version s… | Data Retention Standard v1.0 §1 Retention Periods, clauses 1.1–1.3; Data Retention Standard v1.1 §1 Retention Periods, clauses 1.1–1.4 |
| V01 | How long are emails retained? | answered | ✅ | Emails must be retained for 3 years [S1] [Source status: draft] Emails must be retained for 2 years [S3] Records past their retention period must be securely deleted within 90 days [S2] [Source status: draft] Records past their retention period must be securel… | Data Retention Standard v1.0 §1 Retention Periods, clauses 1.1–1.3; Data Retention Standard v1.1 §1 Retention Periods, clauses 1.1–1.4; Data Retention Standard v1.0 §2 Disposal, clause 2.1; Data Retention Standard v1.1 § |
| V02 | For how long a flight is business class allowed? | answered | ✅ | Business class is permitted only for flights longer than 10 hours. [S1]  What each document / version says: - flight duration for business class:     Travel and Expense Policy v2.0 (current): longer than 10 hours [S1]     Travel and Expense Policy v1.0 (supers… | Travel and Expense Policy v2.0 §3 Booking and Approval, clauses 3.1–3.3; Travel and Expense Policy v1.0 §3 Booking and Approval, clauses 3.1–3.3, p.1 |
| V03 | How quickly must suspected security incidents be reported? | answered | ✅ | Suspected security incidents must be reported to the Security Operations Centre within 24 hours of discovery. [S1] Lost or stolen company devices must be reported within 4 hours. [S1] | Information Security Policy v3.0 §4 Incident Reporting, clauses 4.1–4.2, p.2 |
| V04 | Within how many days must expired records be deleted? | answered | ✅ | Expired records must be deleted within 90 days [S1] [Source status: draft] Expired records must be deleted within 60 days [S2]  What each document / version says: - deadline:     Data Retention Standard v1.0 (current): 90 days [S1]     Data Retention Standard … | Data Retention Standard v1.0 §2 Disposal, clause 2.1; Data Retention Standard v1.1 §2 Disposal, clause 2.1 |
| U01 | How many days of paid annual leave do full-time employees get? | answered | ✅ | [Source status: unknown version status] Full-time employees are entitled to 20 days of paid annual leave per calendar year. [S1] | Leave Policy unversioned (upload #5) §1 Annual Leave, clauses 1.1–1.2 |
| C01 | Compare the expense claim deadline between Travel Policy v1 and v2. | answered | ✅ | [Source status: superseded] Travel Policy v1.0 has a 30-day deadline for expense claims [S3] Travel Policy v2.0 has a 15-day deadline for expense claims [S1]  What each document / version says: - expense claim deadline:     Travel and Expense Policy v2.0 (curr… | Travel and Expense Policy v1.0 §4 Expense Claims, clauses 4.1–4.3, p.2; Travel and Expense Policy v2.0 §4 Expense Claims, clauses 4.1–4.3 |
| C02 | How do the gift limits in the Code of Conduct compare with the Procurement Policy? | answered | ✅ | The gift limits in the Procurement Policy (S1) are lower than those in the Code of Conduct (S2). The Procurement Policy allows gifts up to USD 50, while the Code of Conduct allows gifts up to USD 100. [S1, S2]  What each document / version says: - as asked:   … | Procurement Policy v2.1 §2 Vendor Relationships, clauses 2.1–2.2, p.1; Code of Conduct v4.0 §2 Gifts and Hospitality, clauses 2.1–2.3 |
| C03 | What is the maximum value of a gift I can accept from a vendor? | answered | ✅ | The maximum value of a gift that can be accepted from a vendor is USD 50 according to Procurement Policy (S1). [S1] However, the Code of Conduct (S2) allows employees to accept gifts up to USD 100 per gift. [S2]  What each document / version says: - maximum gi… | Procurement Policy v2.1 §2 Vendor Relationships, clauses 2.1–2.2, p.1; Code of Conduct v4.0 §2 Gifts and Hospitality, clauses 2.1–2.3 |
| Q01 | What is the limit? | needs_clarification | ✅ | Your question is quite general. Which policy or situation do you mean - for example Travel and Expense Policy, Information Security Policy, Code of Conduct? |  |
| N01 | Can I bring my dog to the office? | insufficient_evidence | ✅ | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.48 < threshold 0.50). Please check the relevant policy or ask the policy owner. |  |
| N02 | What is the mileage reimbursement rate for using my personal car on business trips? | insufficient_evidence | ✅ | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.49 < threshold 0.50). Please check the relevant policy or ask the policy owner. |  |
| N03 | How large is the annual bonus for engineers? | insufficient_evidence | ✅ | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.36 < threshold 0.50). Please check the relevant policy or ask the policy owner. |  |
| N04 | Are travel exceptions automatically approved if the manager does not respond within 5 days? | answered | ✅ | Travel exceptions require approval by both the department head and the Finance Director, as per v2.0 §6.1. [S1]  What each document / version says: - Exceptions approval:     Travel and Expense Policy v2.0 (current): approved in writing by both the department … | Travel and Expense Policy v2.0 §6 Exceptions, clause 6.1; Travel and Expense Policy v1.0 §6 Exceptions, clause 6.1, p.2 |
| N05 | Can I expense a gym membership? | insufficient_evidence | ✅ | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.42 < threshold 0.50). Please check the relevant policy or ask the policy owner. |  |

## Failure analysis

No failing questions in this run.
