"""Generate reproducible, fictional job-posting examples for train-only experiments.

These templated examples are supplemental data, not a replacement for EMSCAD
or evidence of real-world performance. The augmentation runner must append them
only after the EMSCAD train/validation/test split has been made.
"""
from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

import pandas as pd


FAKE_SCENARIOS = {
    "upfront_fee": [
        "Candidates must buy a {item} for {amount} before onboarding. The charge is refundable after the first shift.",
        "To activate payroll, send {amount} for a {item}; HR will reimburse it with your first payment.",
        "Shortlisted applicants pay a refundable {amount} placement deposit before receiving the contract.",
    ],
    "identity_harvesting": [
        "Before an interview, send a photo of your government ID and {sensitive} to this recruiter chat.",
        "Reply with your {sensitive} and identity-document number so we can reserve your interview slot.",
        "Upload an ID scan and {sensitive} to the temporary form before we share the employer name.",
    ],
    "fake_check": [
        "We will mail a check for equipment. Deposit it immediately, then forward part of the funds to our approved vendor.",
        "After selection, buy equipment from our designated supplier using the check we send; do not contact the bank about delays.",
        "A remote setup check will arrive before your interview. Transfer the excess to the vendor as soon as it clears.",
    ],
    "money_mule": [
        "Use your personal bank account to receive client transfers and forward them to partners for a {commission} commission.",
        "This role processes payments through your own account. Move incoming funds to the next account each day.",
        "Collect customer payments, convert a portion to cryptocurrency, and send the remainder to our operations wallet.",
    ],
    "unrealistic_pay": [
        "Earn {pay} for {hours} hours per week with no interview, experience, or performance review required.",
        "Guaranteed {pay} each week for simple tasks; every applicant is accepted today.",
        "No experience needed and only {hours} hours weekly. High income is guaranteed regardless of output.",
    ],
    "off_platform_pressure": [
        "Recruiting is handled only through {channel}. Message {handle} now; the vacancy will close in one hour.",
        "Do not contact the company through its careers page. Continue only in this private {channel} group.",
        "Your application expires today. Send a direct message to {handle} and keep the hiring process confidential.",
    ],
    "credential_phishing": [
        "Sign in to the applicant portal at {domain} with your current email password to unlock the job details.",
        "Verify your mailbox password at {domain} before we can schedule an interview.",
        "Use the temporary link {domain} to enter your bank login and confirm direct-deposit eligibility before selection.",
    ],
    "vague_preselection": [
        "You are hired immediately without an interview. Reply YES and pay the processing charge to secure your place.",
        "We selected your profile without reviewing your experience. Send the requested documents and deposit today.",
        "The role is guaranteed and details are shared only after you complete a paid verification step.",
    ],
}

LEGIT_SCENARIOS = {
    "transparent_process": [
        "The hiring process includes an application review, a structured interview, and reference checks with your consent.",
        "Shortlisted applicants will have a video interview with the team, followed by a written offer for review.",
        "Apply through the employer's official careers page. No payment or purchase is required at any stage.",
    ],
    "clear_requirements": [
        "Applicants should have {experience} of relevant experience and be comfortable using standard workplace software.",
        "The posting lists required skills, working hours, reporting manager, and the duties expected in the role.",
        "Candidates may submit a resume and portfolio. The employer will explain any additional documents after selection.",
    ],
    "salary_benefits": [
        "Compensation is {salary} per year, with paid leave and benefits described in the written offer.",
        "The role pays {salary}; final compensation depends on experience and is discussed during interviews.",
        "Work hours and salary range are published in the listing. Benefits are reviewed before an offer is accepted.",
    ],
    "normal_remote_role": [
        "The remote position uses company-managed equipment shipped after hiring. Equipment is not purchased by applicants.",
        "The team works remotely with scheduled check-ins. Applicants are not asked to route funds through personal accounts.",
        "Work-from-home arrangements are confirmed in the offer and include normal onboarding with the named employer.",
    ],
}


def generate_examples(per_class: int = 800, seed: int = 20261213) -> pd.DataFrame:
    """Return a balanced, deterministic set of unique synthetic postings."""
    if per_class < 1:
        raise ValueError("per_class must be positive")
    rng = random.Random(seed)
    roles = [
        "customer support associate", "payroll assistant", "junior data analyst",
        "warehouse coordinator", "marketing assistant", "software tester",
        "accounts clerk", "clinic receptionist", "school office assistant",
        "field service technician", "bookkeeping assistant", "IT help-desk agent",
    ]
    sectors = [
        "health services", "retail operations", "education", "logistics",
        "software services", "manufacturing", "community programs", "finance operations",
    ]
    fake_values = {
        "item": ["starter kit", "background-check package", "workstation bundle", "training license"],
        "amount": ["$49", "$89", "$125", "one week's pay"],
        "sensitive": ["bank details", "tax identification number", "account password", "payroll login"],
        "commission": ["8%", "12%", "a fixed weekly bonus"],
        "pay": ["$2,400", "$3,800", "$5,000", "an unusually high weekly amount"],
        "hours": ["two", "four", "six"],
        "channel": ["Telegram", "WhatsApp", "a private messaging app"],
        "handle": ["@FastTrackHiring", "the private HR account", "the recruiter profile in the message"],
        "domain": ["applicant-access.example.invalid", "secure-careers.example.invalid", "hr-verification.example.invalid"],
    }
    legitimate_values = {
        "experience": ["one to three years", "some customer-service experience", "relevant training or equivalent experience"],
        "salary": ["$42,000–$56,000", "$58,000–$72,000", "an hourly rate listed on the official posting"],
    }

    rows = []
    for label, scenarios, values in (
        (1, FAKE_SCENARIOS, fake_values),
        (0, LEGIT_SCENARIOS, legitimate_values),
    ):
        combinations = []
        for scenario, templates in scenarios.items():
            for template, role, sector in itertools.product(templates, roles, sectors):
                combinations.append((scenario, template, role, sector))
        rng.shuffle(combinations)
        for index in range(per_class):
            scenario, template, role, sector = combinations[index % len(combinations)]
            values_for_row = {key: rng.choice(options) for key, options in values.items()}
            details = template.format(**values_for_row)
            company = rng.choice(["Northstar", "Cedarline", "Harborfield", "Brightpath", "Westbridge", "Juniper"])
            title = f"{role.title()} — {company} {sector.title()}"
            intro = (
                f"{company} is seeking a {role} in {sector}. "
                if label else
                f"{company} is hiring a {role} for its {sector} team. "
            )
            responsibilities = rng.choice([
                "The work includes routine team coordination, record keeping, and service follow-up.",
                "The employee will support daily operations, document completed work, and raise questions with a supervisor.",
                "Responsibilities and reporting arrangements are set out in the job description and discussed at interview.",
            ])
            description = intro + responsibilities + " " + details
            requirements = rng.choice([
                "Applicants should review the role requirements and provide accurate work history.",
                "Clear communication and careful handling of routine tasks are expected.",
                "The employer provides written duties and answers questions during the formal hiring process.",
            ])
            benefits = (
                "Compensation details are shared after the paid training fee is received."
                if label and scenario in {"upfront_fee", "vague_preselection"}
                else "No applicant payment is required; employment terms are provided in writing before acceptance."
            )
            rows.append({
                "title": title, "company_profile": f"{company} operates in the {sector} sector.",
                "description": description, "requirements": requirements, "benefits": benefits,
                "fraudulent": label, "synthetic_scenario": scenario,
                "source": "synthetic_template_v1",
            })
    result = pd.DataFrame(rows)
    result = result.drop_duplicates(subset=["title", "description"])
    if result.groupby("fraudulent").size().min() < per_class * .95:
        raise RuntimeError("Unexpected duplicate collapse in generated examples")
    return result.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--output", default="data/synthetic/job_postings.csv")
    args = parser.parse_args()
    frame = generate_examples(args.per_class, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame):,} synthetic postings to {output}")
    print(frame.groupby(["fraudulent", "synthetic_scenario"]).size().to_string())


if __name__ == "__main__":
    main()

