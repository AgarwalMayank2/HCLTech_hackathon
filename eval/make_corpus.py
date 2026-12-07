"""Generate the synthetic EVALUATION corpus in mixed formats (PDF / DOCX / TXT) -> eval/corpus/.

This corpus is used only by `make eval` / eval/run_eval.py, which index it into a separate, temporary instance.
It is never loaded into the deployed assistant: users upload their own documents.

All content is synthetic ('Orion Synthetic Corp'). The corpus deliberately contains:
  * two versions of the same policy (Travel v1.0 superseded -> v2.0 current) with changed clauses
  * an approved standard plus a newer DRAFT revision (Data Retention v1.0 / v1.1 draft)
  * a document with no version, effective date or status (Leave Policy -> unknown version status)
  * two current documents that give different limits for the same topic (gifts: Code of Conduct vs Procurement)
"""
from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "corpus"

DOCS = {
    "travel_expense_policy_v1.pdf": """Travel and Expense Policy
Version: 1.0
Effective Date: 1 January 2023
Status: Superseded
Owner: Finance Department
Classification: Internal
# 1. Purpose
1.1 This policy sets out the rules for business travel and the reimbursement of travel-related expenses at Orion Synthetic Corp.
# 2. Scope
2.1 This policy applies to all permanent employees and contractors travelling on company business.
# 3. Booking and Approval
3.1 All business travel must be pre-approved by the employee's line manager before booking.
3.2 Economy class must be used for all flights. Business class is permitted for flights longer than 8 hours.
3.3 Hotel accommodation must not exceed USD 180 per night.
[[PAGEBREAK]]
# 4. Expense Claims
4.1 Claims must be submitted within 30 days of trip completion.
4.2 Original receipts are required for every expense above USD 25.
4.3 Late claims may be rejected at the discretion of the Finance Department.
# 5. Per Diem
5.1 A daily meal allowance (per diem) of USD 50 applies for domestic travel and USD 75 for international travel.
# 6. Exceptions
6.1 Exceptions to this policy must be approved in writing by the Finance Director.
""",
    "travel_expense_policy_v2.docx": """Travel and Expense Policy
Version: 2.0
Effective Date: 1 April 2025
Status: Approved
Owner: Finance Department
Classification: Internal
# 1. Purpose
1.1 This policy sets out the rules for business travel and the reimbursement of travel-related expenses at Orion Synthetic Corp.
# 2. Scope
2.1 This policy applies to all permanent employees, contractors and interns travelling on company business.
# 3. Booking and Approval
3.1 All business travel must be pre-approved by the employee's line manager in the travel portal before booking.
3.2 Economy class must be used for all flights. Business class is permitted only for flights longer than 10 hours.
3.3 Hotel accommodation must not exceed USD 200 per night. In the high-cost cities listed in Annex A the limit is USD 260 per night.
# 4. Expense Claims
4.1 Claims must be submitted within 15 days of trip completion.
4.2 Itemised receipts are required for every expense above USD 25.
4.3 Claims submitted after 15 days require a written justification and approval by the department head.
# 5. Per Diem
5.1 A daily meal allowance (per diem) of USD 60 applies for domestic travel and USD 85 for international travel.
# 6. Exceptions
6.1 Exceptions to this policy must be requested before travel and approved in writing by both the department head and the Finance Director.
# 7. Annex A High-Cost Cities
7.1 The high-cost cities are London, New York, Singapore, Zurich and Tokyo.
""",
    "remote_work_policy.txt": """Remote Work Policy
Version: 1.2
Effective Date: 2024-07-01
Status: Approved
Owner: Human Resources
Classification: Internal

# 1. Eligibility
1.1 Employees who have completed their probation period are eligible for remote work.
1.2 Roles that require on-site presence, such as laboratory and facilities roles, are not eligible.

# 2. Working Arrangements
2.1 Eligible employees may work remotely for up to 3 days per week with line manager approval.
2.2 Core collaboration hours are 10:00 to 15:00 local time, during which employees must be reachable.

# 3. Equipment
3.1 The company provides a laptop and one external monitor to remote workers.
3.2 A one-time home office stipend of USD 300 is available on request.

# 4. Security
4.1 Company data must only be accessed through the company VPN.
4.2 Public Wi-Fi may be used only while the VPN is connected.
4.3 Work must not be performed in public places where screens can be overlooked.

# 5. International Remote Work
5.1 Working remotely from another country requires prior approval from HR and Legal and is limited to 20 working days per calendar year.
""",
    "information_security_policy_v3.pdf": """Information Security Policy
Version: 3.0
Effective Date: 15 January 2025
Status: Approved
Owner: CISO Office
Classification: Internal
# 1. Purpose
1.1 This policy defines the minimum information security requirements for all users of Orion Synthetic Corp systems.
# 2. Passwords and Authentication
2.1 Passwords must be at least 14 characters long.
2.2 Multi-factor authentication (MFA) is mandatory for email, VPN and all cloud applications.
2.3 Passwords must not reuse any of the last 10 passwords.
2.4 Passwords only need to be changed when compromise is suspected; there is no periodic expiry.
# 3. Data Classification
3.1 Data is classified as Public, Internal, Confidential or Restricted.
3.2 Restricted data must be encrypted at rest and in transit.
3.3 Confidential and Restricted data must not be stored on personal devices.
[[PAGEBREAK]]
# 4. Incident Reporting
4.1 All suspected security incidents must be reported to the Security Operations Centre within 24 hours of discovery.
4.2 Lost or stolen company devices must be reported within 4 hours.
# 5. Acceptable Use
5.1 Company systems may be used for limited personal use that does not interfere with work.
5.2 Installing unapproved software on company devices is prohibited.
""",
    "leave_policy.txt": """Leave Policy

# 1. Annual Leave
1.1 Full-time employees are entitled to 20 days of paid annual leave per calendar year.
1.2 Up to 5 unused days may be carried forward to the next year and must be used by 31 March.

# 2. Sick Leave
2.1 Employees are entitled to 10 days of paid sick leave per year.
2.2 A medical certificate is required for absences longer than 2 consecutive days.

# 3. Parental Leave
3.1 Primary caregivers are entitled to 26 weeks of paid parental leave.
3.2 Secondary caregivers are entitled to 4 weeks of paid parental leave.
""",
    "code_of_conduct.txt": """Code of Conduct
Version: 4.0
Effective Date: 1 March 2024
Status: Approved
Owner: Ethics Office
Classification: Public

# 1. Conflicts of Interest
1.1 Employees must disclose any personal relationship or financial interest that could influence a business decision.

# 2. Gifts and Hospitality
2.1 Employees may accept gifts from business partners with a value of up to USD 100 per gift.
2.2 Gifts with a value above USD 100 must be declared in the gifts register and approved by the line manager.
2.3 Cash or cash equivalents must never be accepted.

# 3. Speaking Up
3.1 Concerns can be raised anonymously through the ethics hotline.
""",
    "procurement_policy.pdf": """Procurement Policy
Version: 2.1
Effective Date: 1 September 2024
Status: Approved
Owner: Procurement Department
Classification: Internal
# 1. Purchasing Thresholds
1.1 Purchases up to USD 5,000 require one written quote.
1.2 Purchases between USD 5,000 and USD 50,000 require three competitive quotes.
1.3 Purchases above USD 50,000 require a formal tender.
# 2. Vendor Relationships
2.1 Employees involved in vendor selection must not accept gifts from vendors with a value exceeding USD 50.
2.2 All vendor hospitality must be recorded in the gifts register.
# 3. Approvals
3.1 Purchase orders above USD 10,000 must be approved by the Finance Director.
""",
    "data_retention_standard_v1.txt": """Data Retention Standard
Version: 1.0
Effective Date: 2024-02-01
Status: Approved
Owner: Legal Department
Classification: Internal

# 1. Retention Periods
1.1 Financial records must be retained for 7 years.
1.2 HR records must be retained for 6 years after employment ends.
1.3 Email must be retained for 3 years.

# 2. Disposal
2.1 Records past their retention period must be securely deleted within 90 days.
""",
    "data_retention_standard_v1_1_draft.txt": """Data Retention Standard
Version: 1.1
Effective Date: 2025-06-01
Status: Draft
Owner: Legal Department
Classification: Internal

# 1. Retention Periods
1.1 Financial records must be retained for 7 years.
1.2 HR records must be retained for 6 years after employment ends.
1.3 Email must be retained for 2 years.
1.4 CCTV footage must be retained for 30 days.

# 2. Disposal
2.1 Records past their retention period must be securely deleted within 60 days.
""",
}


def _blocks(text: str):
    for line in text.strip("\n").splitlines():
        if line.strip() == "[[PAGEBREAK]]":
            yield "pagebreak", ""
        elif line.startswith("# "):
            yield "heading", line[2:]
        elif line.strip():
            yield "para", line.strip()


def write_txt(path: Path, text: str):
    path.write_text(text.replace("[[PAGEBREAK]]\n", ""), encoding="utf-8")


def write_docx(path: Path, text: str):
    import docx

    d = docx.Document()
    first = True
    for kind, t in _blocks(text):
        if first:
            d.add_heading(t, level=0)
            d.core_properties.title = t
            first = False
        elif kind == "heading":
            d.add_heading(t, level=1)
        elif kind == "para":
            d.add_paragraph(t)
    d.save(str(path))


def write_pdf(path: Path, text: str):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    ss = getSampleStyleSheet()
    story, title = [], None
    for kind, t in _blocks(text):
        if title is None:
            title = t
            story += [Paragraph(t, ss["Title"]), Spacer(1, 6)]
        elif kind == "heading":
            story += [Spacer(1, 6), Paragraph(t, ss["Heading2"])]
        elif kind == "pagebreak":
            story.append(PageBreak())
        else:
            story.append(Paragraph(t, ss["BodyText"]))
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Orion Synthetic Corp (synthetic)").build(story)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        p = OUT / name
        {".txt": write_txt, ".docx": write_docx, ".pdf": write_pdf}[p.suffix](p, text)
        print("wrote", p)


if __name__ == "__main__":
    main()
