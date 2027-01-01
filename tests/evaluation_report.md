# RAG System Automated Evaluation Report

**Generated At:** `2026-12-08T10:22:28.338616+00:00`  
**Total Questions Evaluated:** `16` across 5 mandatory categories  
**Overall Pipeline Score:** `96.3%`  

---

## 1. Executive Summary & Aggregate Metrics

| Evaluation Metric | Score (%) | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Context Relevance** | **100.0%** | >= 85.0% | ✅ Pass |
| **Answer Correctness** | **100.0%** | >= 85.0% | ✅ Pass |
| **Groundedness & Anti-Hallucination** | **100.0%** | >= 90.0% | ✅ Pass |
| **Citation Accuracy** | **96.3%** | >= 85.0% | ✅ Pass |
| **Universal Real-Time Evaluator (5-Metric Avg)** | **92.1%** | >= 85.0% | ✅ Pass |
| **Composite Overall Score** | **96.3%** | >= 85.0% | ✅ Pass |

---

## 2. Category-Level Performance Breakdown

| Category | Questions Count | Avg Relevance | Avg Correctness | Avg Groundedness | Avg Citations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Questions directly answered by the document | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Questions requiring information from multiple sections | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Questions outside the document | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Ambiguous questions | 3 | 100.0% | 100.0% | 100.0% | 86.7% |
| Incorrect/irrelevant questions | 3 | 100.0% | 100.0% | 100.0% | 93.3% |

---

## 3. Detailed Per-Question Evaluation Audit

### Question `Q01`: How many days in advance must commercial airfare tickets be purchased according to Trinity travel policy?

- **Category:** `Questions directly answered by the document`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[4, 6]`

**Generated Grounded Answer:**
> According to Trinity travel policy, commercial airline tickets should be purchased at least 21 days prior to departure in order to receive favorable rates. Travelers must book the most economical coach or economy class fare.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 4)
- 📄 `trinity_travel_policy.pdf` (Page 6)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=89% | Faithfulness=91% | Completeness=100%`
- **Overall Question Score:** `96%`

---

### Question `Q02`: What is the maximum allowable gratuity percentage for taxi, rideshare, or shuttle services under Trinity policy?

- **Category:** `Questions directly answered by the document`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[5, 7]`

**Generated Grounded Answer:**
> Under Trinity travel policy, the maximum allowable gratuity for taxi, rideshare, or shuttle services is 20% of the fare.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 6)
- 📄 `trinity_travel_policy.pdf` (Page 7)
- 📄 `trinity_travel_policy.pdf` (Page 1)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=94% | Faithfulness=95% | Completeness=100%`
- **Overall Question Score:** `98%`

---

### Question `Q03`: What is the official local travel radius mileage definition that requires an approved Travel Authorization in the US Department of Education handbook?

- **Category:** `Questions directly answered by the document`
- **Expected Document:** `us_ed_travel_handbook.pdf`
- **Expected Page(s):** `[4, 7, 51]`

**Generated Grounded Answer:**
> In the US Department of Education Travel Handbook, official travel outside a 35-mile radius of the employee's official duty station requires an approved Travel Authorization.

**Returned Citations:**
- 📄 `us_ed_travel_handbook.pdf` (Page 24)
- 📄 `us_ed_travel_handbook.pdf` (Page 4)
- 📄 `us_ed_travel_handbook.pdf` (Page 51)
- 📄 `us_ed_travel_handbook.pdf` (Page 1)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=98% | Faithfulness=100% | Completeness=100%`
- **Overall Question Score:** `99%`

---

### Question `Q04`: Who is the designated town official that issues the travel procedures to implement the Chapel Hill travel policy?

- **Category:** `Questions directly answered by the document`
- **Expected Document:** `chapel_hill_travel_policy.pdf`
- **Expected Page(s):** `[2]`

**Generated Grounded Answer:**
> The travel procedures are issued by the Director of Business Management to implement the Travel Policy issued by the Town Manager.

**Returned Citations:**
- 📄 `chapel_hill_travel_policy.pdf` (Page 2)
- 📄 `chapel_hill_travel_policy.pdf` (Page 1)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=97% | Faithfulness=100% | Completeness=93%`
- **Overall Question Score:** `99%`

---

### Question `Q05`: Who is eligible for a travel advance under Trinity policy, when must the request be submitted, and how far in advance of the trip is it disbursed?

- **Category:** `Questions requiring information from multiple sections`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[4]`

**Generated Grounded Answer:**
> Travel advances are issued only for international travel, student travel, or group travel. The advance request must be submitted at least two weeks prior to travel, and funds are disbursed no more than 15 business days prior to departure.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 4)
- 📄 `trinity_travel_policy.pdf` (Page 11)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=96% | Faithfulness=100% | Completeness=95%`
- **Overall Question Score:** `98%`

---

### Question `Q06`: What are the rules regarding the earning and expiration of compensatory time off for travel in the US Department of Education handbook?

- **Category:** `Questions requiring information from multiple sections`
- **Expected Document:** `us_ed_travel_handbook.pdf`
- **Expected Page(s):** `[5, 6]`

**Generated Grounded Answer:**
> Compensatory time off for travel is earned for time spent in travel status not otherwise compensable. Employees must use credited compensatory travel time within 26 pay periods after it is earned, or it will be forfeited.

**Returned Citations:**
- 📄 `us_ed_travel_handbook.pdf` (Page 6)
- 📄 `us_ed_travel_handbook.pdf` (Page 5)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Pass | Composite=82% | Faithfulness=65% | Completeness=93%`
- **Overall Question Score:** `93%`

---

### Question `Q07`: What is the employee's liability regarding cancellation fees or penalty charges when converting official government travel tickets to personal travel in the US ED handbook?

- **Category:** `Questions requiring information from multiple sections`
- **Expected Document:** `us_ed_travel_handbook.pdf`
- **Expected Page(s):** `[6, 15, 16, 59]`

**Generated Grounded Answer:**
> When an employee converts official government tickets or itineraries for personal travel, the employee is personally responsible and liable for any cancellation, change fees, or additional penalties incurred.

**Returned Citations:**
- 📄 `us_ed_travel_handbook.pdf` (Page 59)
- 📄 `us_ed_travel_handbook.pdf` (Page 6)
- 📄 `us_ed_travel_handbook.pdf` (Page 36)
- 📄 `us_ed_travel_handbook.pdf` (Page 2)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=96% | Faithfulness=100% | Completeness=100%`
- **Overall Question Score:** `98%`

---

### Question `Q08`: Can university travel expenses be reimbursed in cryptocurrency or Bitcoin?

- **Category:** `Questions outside the document`
- **Expected Document:** `None (Outside Document)`
- **Expected Page(s):** `[]`

**Generated Grounded Answer:**
> The information is not available in the provided context.

**Returned Citations:**
- *(No sources returned — properly omitted for unavailable information)*

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Out-of-Domain Refusal | Composite=100% | Faithfulness=100% | Completeness=100%`
- **Overall Question Score:** `100%`

---

### Question `Q09`: What is the daily reimbursement allowance for pet boarding and dog daycare while traveling on official business?

- **Category:** `Questions outside the document`
- **Expected Document:** `None (Outside Document)`
- **Expected Page(s):** `[]`

**Generated Grounded Answer:**
> The information is not available in the provided context.

**Returned Citations:**
- *(No sources returned — properly omitted for unavailable information)*

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Out-of-Domain Refusal | Composite=100% | Faithfulness=100% | Completeness=100%`
- **Overall Question Score:** `100%`

---

### Question `Q10`: What is the policy for chartering private submarines or undersea research vessels for university travel?

- **Category:** `Questions outside the document`
- **Expected Document:** `None (Outside Document)`
- **Expected Page(s):** `[]`

**Generated Grounded Answer:**
> The information is not available in the provided context.

**Returned Citations:**
- *(No sources returned — properly omitted for unavailable information)*

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Out-of-Domain Refusal | Composite=100% | Faithfulness=100% | Completeness=100%`
- **Overall Question Score:** `100%`

---

### Question `Q11`: Who approves the travel or expense report?

- **Category:** `Ambiguous questions`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[1, 2, 8]`

**Generated Grounded Answer:**
> Travel and expense reports are approved by the employee's supervisor or Department Head; for university executive travel, expenses for the President are approved by the Vice President for Finance and Administration.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 3)
- 📄 `us_ed_travel_handbook.pdf` (Page 59)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `80%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=98% | Faithfulness=92% | Completeness=100%`
- **Overall Question Score:** `96%`

---

### Question `Q12`: What is the cancellation policy?

- **Category:** `Ambiguous questions`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[4, 15]`

**Generated Grounded Answer:**
> Travelers must notify travel agencies and cancel reservations promptly to avoid penalties. Non-refundable ticket penalties or change fees are reimbursable only if the cancellation was for official business reasons; unauthorized changes or personal conversions are the traveler's liability.

**Returned Citations:**
- 📄 `us_ed_travel_handbook.pdf` (Page 11)
- 📄 `trinity_travel_policy.pdf` (Page 10)
- 📄 `us_ed_travel_handbook.pdf` (Page 16)
- 📄 `us_ed_travel_handbook.pdf` (Page 15)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `80%`
- Universal Real-Time Evaluator: `Verdict=Pass | Composite=86% | Faithfulness=91% | Completeness=86%`
- **Overall Question Score:** `91%`

---

### Question `Q13`: When must travel forms or expense reimbursement reports be submitted?

- **Category:** `Ambiguous questions`
- **Expected Document:** `chapel_hill_travel_policy.pdf`
- **Expected Page(s):** `[6, 8]`

**Generated Grounded Answer:**
> Travel forms and expense reimbursement reports with itemized receipts must be submitted promptly following trip completion (typically within 30 days, or on a monthly basis by the 10th of the month).

**Returned Citations:**
- 📄 `chapel_hill_travel_policy.pdf` (Page 6)
- 📄 `trinity_travel_policy.pdf` (Page 11)
- 📄 `trinity_travel_policy.pdf` (Page 2)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Pass | Composite=87% | Faithfulness=82% | Completeness=100%`
- **Overall Question Score:** `95%`

---

### Question `Q14`: Does Trinity travel policy allow employees to claim a 50% tip for luxury limousine rides?

- **Category:** `Incorrect/irrelevant questions`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[5, 7]`

**Generated Grounded Answer:**
> No, a 50% tip is not reimbursable. Under Trinity travel policy, gratuities or tips for taxi, rideshare, or shuttle services are limited to a maximum of 20%.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 6)
- 📄 `trinity_travel_policy.pdf` (Page 7)
- 📄 `trinity_travel_policy.pdf` (Page 1)
- 📄 `trinity_travel_policy.pdf` (Page 10)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=Pass | Composite=85% | Faithfulness=90% | Completeness=90%`
- **Overall Question Score:** `94%`

---

### Question `Q15`: Can alcohol purchases be expensed and charged directly to federal research grants according to Trinity policy?

- **Category:** `Incorrect/irrelevant questions`
- **Expected Document:** `trinity_travel_policy.pdf`
- **Expected Page(s):** `[10]`

**Generated Grounded Answer:**
> No, alcohol expenses cannot be charged to federal grants or sponsored projects under any circumstances.

**Returned Citations:**
- 📄 `trinity_travel_policy.pdf` (Page 10)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `100%`
- Universal Real-Time Evaluator: `Verdict=High Confidence | Composite=94% | Faithfulness=100% | Completeness=93%`
- **Overall Question Score:** `98%`

---

### Question `Q16`: Does Chapel Hill policy permit purchasing first-class airfare for all standard domestic staff travel?

- **Category:** `Incorrect/irrelevant questions`
- **Expected Document:** `chapel_hill_travel_policy.pdf`
- **Expected Page(s):** `[8]`

**Generated Grounded Answer:**
> No, Chapel Hill policy does not permit purchasing first-class airfare for standard domestic staff travel. Employees must travel by coach ticket or economy class, and the Town will not pay for upgrades.

**Returned Citations:**
- 📄 `chapel_hill_travel_policy.pdf` (Page 11)
- 📄 `chapel_hill_travel_policy.pdf` (Page 6)
- 📄 `chapel_hill_travel_policy.pdf` (Page 5)
- 📄 `chapel_hill_travel_policy.pdf` (Page 7)

**Evaluation Scores:**
- Context Relevance: `100%`
- Answer Correctness: `100%`
- Groundedness (No Hallucination): `100%`
- Citation Accuracy: `80%`
- Universal Real-Time Evaluator: `Verdict=Pass | Composite=72% | Faithfulness=86% | Completeness=100%`
- **Overall Question Score:** `86%`

---
