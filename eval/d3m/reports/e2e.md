# D3M evaluation — stage 5-8: end to end

Generated 2026-12-07T15:43:30 with `Qwen/Qwen3-Embedding-0.6B` (st) + `qwen3-4b` (vllm); 77 questions. Headline metric of each stage in **bold**.

| Stage | Metric | Value |
|---|---|---|
| Retrieval (served candidates, n=69) | **recall@6** / recall@1 / precision@6 / MRR | **0.981** / 0.785 / 0.188 / 0.896 |
| Context sent to the LLM | **context recall** / context precision / passages | **0.951** / 0.317 / 5.0 |
| Generation (answerable) | **answer accuracy** / fact recall / token F1 | **0.758** / 0.780 / 0.337 |
| Generation | numeric hallucination rate (answered questions) | 0.000 |
| Citations | **citation precision** / citation recall | **0.779** / 0.949 |
| Grounding verifier | claim groundedness (kept / generated) | 0.983 (170 kept, 3 dropped) |
| Abstention | **F1** / precision / recall | **0.364** / 0.286 / 0.500 |
| Abstention | false-abstention rate (answerable) · abstained at gate / by LLM | 0.151 · 12 / 4 |
| End to end | **overall accuracy** | **0.727** |
| End to end | latency p50 / p95 (ms) | 3944 / 18266 |

Accuracy by category: ambiguous 1/2, conditional 9/11, cross_reference 1/1, definition 5/8, exception 3/5, factual 9/9, factual_numeric 5/5, false_premise 3/3, list 5/5, metadata 0/5, multi_hop 4/5, paraphrase 3/4, procedural 3/3, scope 1/3, unanswerable 4/8

## Where failures happen (first stage that went wrong)

- relevance gate (evidence retrieved, but score below threshold): 9
- generation (required fact missing from the answer): 4
- abstention (answered an unanswerable question): 4
- context assembly (evidence retrieved but not sent to the LLM): 2
- generation (LLM abstained although evidence was in context): 1
- context assembly (only part of the evidence reached the LLM): 1

## Per-question results

| ID | Status | OK | ctx recall | cite prec | facts | Stage | Answer (truncated) |
|---|---|---|---|---|---|---|---|
| DEF01 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.39 < threshold 0.50). Please check the relevant policy or ask t… |
| DEF02 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | The regulation defines a flight cancellation as 'non-operation of a flight which was previously planned to be operated and on which at least one place was reserved for a passenger.' [S6] |
| DEF03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Denied boarding is defined as a refusal to carry a passenger or passenger holding confirmed ticket on a flight although he/she has presented himself/herself for… |
| DEF04 | answered | ❌ | 0.00 | 0.00 | 0.00 | context assembly (evidence retrieved but not sent to the LLM) | [Source status: unknown version status] Downgrading refers to a situation where a passenger is involuntarily carried in a class lower than that for which the ticket is purchased, and the airline must … |
| DEF05 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.46 < threshold 0.50). Please check the relevant policy or ask t… |
| DEF06 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The final destination of a passenger with directly connecting flights is defined as the destination of the last flight in the itinerary. [S1] |
| DEF07 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] A person with reduced mobility is defined in CAR Section 3, Series M, Part I. [S1] |
| DEF08 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The CAR defines an airline as an air transport undertaking with a valid Operating Permit operating Scheduled or Non Scheduled services. [S3] |
| DB01 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] An amount equal to 200% of booked one-way basic fare plus airline fuel charge, subject to maximum of INR 10,000, in case airline arranges alternate flight that … |
| DB02 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The compensation for denied boarding when the alternate flight departs more than 24 hours after the booked departure is 400% of the booked one-way basic fare pl… |
| DB03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] If you are denied boarding and do not want an alternate flight, you are entitled to a refund of full value of ticket and compensation equal to 400% of booked on… |
| DB04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] An airline is not liable to pay any compensation to a passenger denied boarding against their will if an alternate flight is arranged that is scheduled to depar… |
| DB05 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] When a flight is overbooked, the airline must first ask for volunteers to give up their seats so as to make seats available for other booked passengers to trave… |
| DB06 | answered | ✅ | 1.00 | 0.25 | 1.00 |  | [Source status: unknown version status] A passenger booked on connecting flights of the same airline or of the other airline shall be compensated by the airline of the first flight for the first leg i… |
| CX01 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] An airline must inform passengers of a flight cancellation at least two weeks before the scheduled departure time. [S1] [Source status: unknown version status] … |
| CX02 | answered | ✅ | 1.00 | 0.33 | 1.00 |  | [Source status: unknown version status] The airline must offer an alternate flight or refund the ticket as acceptable to the passenger if the cancellation is informed less than two weeks before depart… |
| CX03 | answered | ❌ | 1.00 | 0.40 | 0.00 | generation (required fact missing from the answer) | [Source status: unknown version status] Compensation for a cancelled flight with a block time of 45 minutes and not being informed in time is INR 7,500 or the booked one-way basic fare plus airline fu… |
| CX04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The cancellation compensation for a flight with a block time of 1.5 hours is INR 7,500 or booked one-way basic fare plus airline fuel charge, whichever is less.… |
| CX05 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The cancellation compensation for a flight with a block time of 3 hours is INR 10,000 or the booked one-way basic fare plus airline fuel charge, whichever is le… |
| CX06 | answered | ✅ | 1.00 | 0.17 | 1.00 |  | [Source status: unknown version status] The airline must compensate the passenger for the first leg in accordance with Para 3.2.2 of this CAR when the passenger has been delayed at the departure stati… |
| CX07 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Passengers who have not provided adequate contact information (email id or a phone number) at the time of making booking or when the ticket for firm travel on t… |
| CX08 | answered | ❌ | 1.00 | 0.67 | 0.00 | generation (required fact missing from the answer) | [Source status: unknown version status] Cancellation compensation is not payable if the flight was cancelled due to a natural disaster. [S1, S2, S3] |
| CX09 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The refund of air tickets is governed by CAR Section 3, Series M, Part II. [S1] |
| DL01 | answered | ✅ | 1.00 | 0.33 | 1.00 |  | [Source status: unknown version status] The airline must provide meals and refreshments if the delay is 2 hours or more for flights with a block time of up to 2 ½ hrs. [S1] [Source status: unknown ver… |
| DL02 | answered | ❌ | 1.00 | 1.00 | 0.00 | generation (required fact missing from the answer) | [Source status: unknown version status] For a flight with a block time of 4 hours, the delay must be 4 hours or more before the airline provides facilities. [S1] |
| DL03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] For long flights with a block time over 5 hours, the delay that triggers the airline's obligation to provide facilities is 4 hours or more. [S1] |
| DL04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | When a domestic flight is expected to be delayed for more than 6 hours from the published scheduled time of departure or previously revised departure time (communicated more than 24 hours prior to ori… |
| DL05 | answered | ✅ | 1.00 | 0.67 | 1.00 |  | [Source status: unknown version status] An airline is required to provide hotel accommodation for a delayed flight if the delay meets the criteria outlined in 3.4.1 and 3.4.3 of the document. [S1, S2,… |
| DL06 | answered | ✅ | 1.00 | 0.50 | 1.00 |  | [Source status: unknown version status] You are entitled to hotel accommodation if the delay is 2 hours or more for flights with a block time of up to 2 ½ hrs, 3 hours or more for flights with a block… |
| DL07 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The burden of proof concerning whether and when a passenger was informed of a flight delay rests with the operating airline. [S1] |
| DL08 | answered | ✅ | 0.50 | 0.14 | 1.00 |  | [Source status: unknown version status] Airlines must provide meals and hotel accommodation if a flight is delayed due to bad weather. [S1, S2, S3, S4] [Source status: unknown version status] The dela… |
| DG01 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The airline must reimburse a passenger involuntarily downgraded on a domestic flight 75% of the cost of the ticket including taxes. [S1] |
| DG02 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The downgrade reimbursement for an international flight of 1,200 km is 30% of the cost of the ticket including taxes. [S1] |
| DG03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The downgrade reimbursement for an international flight of 2,500 km is 50% of the cost of the ticket including taxes. [S1] |
| DG04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The downgrade reimbursement for an international flight longer than 3,500 km is 75% of the cost of the ticket including taxes. [S1] |
| GN01 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The amount of compensation foreign carriers must pay passengers is determined by the regulations of their country of origin or as specified in paragraphs 3.2.2/… |
| GN02 | answered | ✅ | 1.00 | 0.25 | 1.00 |  | [Source status: unknown version status] Denied boarding or cancellation compensation can be paid in cash, by bank transfer, or with the signed agreement of the passenger in the form of travel vouchers… |
| GN03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Passengers must be offered free of charge meals and refreshments in relation to waiting time and hotel accommodation when necessary (including transfers). [S1] |
| GN04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Airlines must pay particular attention to the needs of persons with reduced mobility and any other person (s) accompanying them. [S1] |
| GN05 | answered | ✅ | 1.00 | 0.20 | 1.00 |  | [Source status: unknown version status] Passengers can file a grievance about denied boarding, cancellation or delay by complaining directly to the airline. [S1] [Source status: unknown version status… |
| GN06 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] If a passenger is not satisfied with how the airline or Air Sewa resolved the grievance, they can complain to any statutory body/court set up under relevant app… |
| GN07 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] If the airline moves your flight to a different airport in the same city, the airline shall bear the cost of transferring the passenger to/from that alternate a… |
| GN08 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Each airline must appoint a Nodal officer and Appellate Authority to settle passenger grievances. [S1] |
| GN09 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] Airlines must submit data on denied boarding, cancellations, and delays to DGCA before the tenth day of the next month. [S1] |
| GN10 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] A unique reference number must be issued to every complaint registered with the airline's grievance mechanism. [S1] |
| GN11 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The airline or agent must present the different journey options to a passenger in the order: non stop flights, flights with intermediate stops but without a cha… |
| GN12 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The airline or its designated travel agent must provide passengers with a computer print-out containing the identity of the airline providing the service, chang… |
| GN13 | answered | ✅ | 1.00 | 0.20 | 1.00 |  | [Source status: unknown version status] Airlines must publish their policies on compensation, refunds and facilities on their respective websites as part of their passenger Charter of Rights. [S1] [So… |
| SC01 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.49 < threshold 0.50). Please check the relevant policy or ask t… |
| SC02 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.44 < threshold 0.50). Please check the relevant policy or ask t… |
| SC03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The airline that operates the flight is responsible for complying with this CAR, regardless of whether the aircraft is operated under a wet lease. [S1] |
| SC04 | insufficient_evidence | ❌ | 1.00 | – | 1.00 | generation (LLM abstained although evidence was in context) | The uploaded documents do not establish this. The model's statements could not be verified against the retrieved passages. Please check the relevant policy or ask the policy owner. |
| SC05 | answered | ✅ | 1.00 | 0.50 | 1.00 |  | [Source status: unknown version status] Extraordinary circumstances (force majeure) under this CAR include events beyond the control of the airline, such as political instability, natural disaster, ci… |
| MD01 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.40 < threshold 0.50). Please check the relevant policy or ask t… |
| MD02 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.44 < threshold 0.50). Please check the relevant policy or ask t… |
| MD03 | insufficient_evidence | ❌ | 0.00 | – | 0.00 | context assembly (evidence retrieved but not sent to the LLM) | The uploaded documents do not establish this. The document does not provide information about who signed the Civil Aviation Requirement. The document only describes the content and version details, bu… |
| MD04 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.34 < threshold 0.50). Please check the relevant policy or ask t… |
| MD05 | insufficient_evidence | ❌ | – | – | 0.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.45 < threshold 0.50). Please check the relevant policy or ask t… |
| PA01 | answered | ❌ | 1.00 | 1.00 | 0.50 | generation (required fact missing from the answer) | [Source status: unknown version status] You can claim up to INR 20,000 if the airline arranges an alternate flight that departs more than 24 hours after your original scheduled departure. [S1] [Source… |
| PA02 | answered | ✅ | 1.00 | 0.33 | 1.00 |  | [Source status: unknown version status] You are entitled to compensation based on the block time of your flight. [S1] [Source status: unknown version status] The compensation is either INR 5,000 or th… |
| PA03 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] You are entitled to a refund of 75% of the cost of your ticket including taxes. [S1] |
| PA04 | answered | ✅ | 1.00 | 1.00 | 1.00 |  | [Source status: unknown version status] The airline can offer compensation in the form of travel vouchers if the passenger agrees in writing. [S1] |
| PA05 | answered | ❌ | 0.67 | 0.33 | 0.00 | context assembly (only part of the evidence reached the LLM) | [Source status: unknown version status] You are entitled to facilities at the airport while waiting for the replacement flight. [S1, S2] [Source status: unknown version status] The compensation amount… |
| PA06 | answered | ✅ | 1.00 | 0.67 | 1.00 |  | [Source status: unknown version status] The compensation rules for a foreign airline downgrading a passenger on a long international flight from India are governed by the regulations of the airline's … |
| FP01 | answered | ✅ | 1.00 | 0.50 | 1.00 |  | [Source status: unknown version status] Denied boarding compensation is capped at INR 50,000 [S1, S2]  Not covered by the documents: The sources do not explicitly state that denied boarding compensati… |
| FP02 | answered | ✅ | 1.00 | 0.20 | 1.00 |  | [Source status: unknown version status] If airlines give only three weeks' notice before cancelling a flight, they are still required to offer an alternate flight or refund the ticket as acceptable to… |
| FP03 | insufficient_evidence | ✅ | 1.00 | – | 1.00 |  | The uploaded documents do not establish this. The sources do not specify the amount of cash compensation for a 3-hour flight delay. They only mention the mode of compensation (cash, bank transfer, or … |
| NA01 | answered | ❌ | – | – | 1.00 | abstention (answered an unanswerable question) | [Source status: unknown version status] Compensation for lost or damaged checked baggage is not directly addressed in the provided sources. [S1, S2, S3, S4, S5, S6]  Not covered by the documents: The … |
| NA02 | insufficient_evidence | ✅ | – | – | 1.00 |  | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.49 < threshold 0.50). Please check the relevant policy or ask t… |
| NA03 | insufficient_evidence | ✅ | – | – | 1.00 |  | The uploaded documents do not establish this. The sources provided do not explicitly state the penalty that DGCA imposes on airlines that fail to comply with this CAR. The sources describe obligations… |
| NA04 | insufficient_evidence | ✅ | – | – | 1.00 |  | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.47 < threshold 0.50). Please check the relevant policy or ask t… |
| NA05 | answered | ❌ | – | – | 1.00 | abstention (answered an unanswerable question) | [Source status: unknown version status] The airline's liability limit for death or injury of a passenger on an international flight is not directly addressed in the provided sources. [S1, S2, S3, S4, … |
| NA06 | insufficient_evidence | ✅ | – | – | 1.00 |  | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.49 < threshold 0.50). Please check the relevant policy or ask t… |
| NA07 | answered | ❌ | – | – | 1.00 | abstention (answered an unanswerable question) | [Source status: unknown version status] The airline must process a refund for a cancelled ticket within 24 hours of the scheduled time of departure if the passenger was informed of the cancellation le… |
| NA08 | answered | ❌ | – | – | 1.00 | abstention (answered an unanswerable question) | [Source status: unknown version status] The maximum number of seats an airline may overbook on a flight is not explicitly stated in the provided sources. [S1, S2]  Not covered by the documents: The so… |
| AM01 | insufficient_evidence | ❌ | – | – | 1.00 | relevance gate (evidence retrieved, but score below threshold) | The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this (best match score 0.44 < threshold 0.50). Please check the relevant policy or ask t… |
| AM02 | answered | ✅ | 1.00 | 0.33 | 1.00 |  | [Source status: unknown version status] Passengers are entitled to 2 hours or more in case of flights with a block time of up to 2 ½ hrs; 3 hours or more in case of flights with a block time of more t… |

## Failure details

- **DEF01** (definition, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['first moves'], ['comes to rest', 'rest at the end']]
- **DEF04** (definition, expected answer, got answered): context assembly (evidence retrieved but not sent to the LLM). missing facts [['lower class']]
- **DEF05** (definition, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['surrender', 'give up']]
- **CX03** (conditional, expected answer, got answered): generation (required fact missing from the answer). missing facts [['5,000', '5000']]
- **CX08** (exception, expected answer, got answered): generation (required fact missing from the answer). missing facts [['extraordinary', 'force majeure', 'beyond the control']]
- **DL02** (conditional, expected answer, got answered): generation (required fact missing from the answer). missing facts [['3 hours', 'three hours']]
- **SC01** (scope, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['non-scheduled', 'non scheduled', 'nonscheduled']]
- **SC02** (scope, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['133'], ['Aircraft Rules']]
- **SC04** (exception, expected answer, got insufficient_evidence): generation (LLM abstained although evidence was in context). verifier dropped 1 claim(s)/position(s)
- **MD01** (metadata, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['15'], ['February', 'Feb', '02'], ['2023']]
- **MD02** (metadata, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['Rev. 4', 'Rev 4', 'Revision 4', 'revision 4', 'Revision No. 4', '4th revision'], ['25']]
- **MD03** (metadata, expected answer, got insufficient_evidence): context assembly (evidence retrieved but not sent to the LLM). missing facts [['Arun Kumar']]
- **MD04** (metadata, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['23-15/2016']]
- **MD05** (metadata, expected answer, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). missing facts [['August', 'Aug'], ['2010']]
- **PA01** (paraphrase, expected answer, got answered): generation (required fact missing from the answer). missing facts [['400%', '400 %', '400 percent']]
- **PA05** (multi_hop, expected answer, got answered): context assembly (only part of the evidence reached the LLM). missing facts [['meal', 'refreshment']]
- **NA01** (unanswerable, expected abstain, got answered): abstention (answered an unanswerable question). 
- **NA05** (unanswerable, expected abstain, got answered): abstention (answered an unanswerable question). 
- **NA07** (unanswerable, expected abstain, got answered): abstention (answered an unanswerable question). 
- **NA08** (unanswerable, expected abstain, got answered): abstention (answered an unanswerable question). 
- **AM01** (ambiguous, expected answer_or_clarify, got insufficient_evidence): relevance gate (evidence retrieved, but score below threshold). 
