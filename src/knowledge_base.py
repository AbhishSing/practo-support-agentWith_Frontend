"""Practo clinic-policy knowledge base (Part 1, Task 2).

Contains 12 original policy documents (3-4 sentences each) covering every
required healthcare topic in the Practo scenario.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class PolicyDocument:
    doc_id: str
    topic: str
    title: str
    content: str


KNOWLEDGE_BASE: List[PolicyDocument] = [
    PolicyDocument(
        doc_id="doc_01_booking",
        topic="appointment-booking policy",
        title="Appointment Booking Policy",
        content=(
            "Patients can book outpatient clinic or video consultations up to 30 days in advance "
            "through the Practo portal or clinic desk. Each confirmed booking receives a unique "
            "appointment record ID (such as APT-1001) along with an SMS and email confirmation. "
            "Same-day walk-in slots are subject to physician availability and close 2 hours before "
            "the clinic session ends. A valid government photo ID must be presented at check-in for "
            "first-time in-clinic visits."
        ),
    ),
    PolicyDocument(
        doc_id="doc_02_cancellation",
        topic="cancellation/rescheduling window",
        title="Cancellation and Rescheduling Window",
        content=(
            "Appointments may be cancelled or rescheduled free of charge up to 4 hours before the "
            "scheduled consultation start time. Cancellations made within 4 hours of the slot or "
            "marked as a No-Show incur a INR 150 late-cancellation administrative fee, while the "
            "remaining prepaid consultation amount is refunded within 5 business days. Each booking "
            "may be rescheduled up to two times before requiring a fresh appointment. Clinic-initiated "
            "cancellations due to doctor emergencies always qualify for a 100% refund or priority rebooking."
        ),
    ),
    PolicyDocument(
        doc_id="doc_03_fees",
        topic="consultation-fee structure by specialty",
        title="Consultation Fee Structure by Specialty",
        content=(
            "Standard outpatient consultation fees vary by medical specialty and clinician seniority "
            "across Practo partner clinics. General Medicine visits range from INR 400 to INR 700, "
            "Pediatrics from INR 500 to INR 850, and Dermatology from INR 600 to INR 1,000. "
            "Orthopedics consultations are priced between INR 700 and INR 1,200, while Cardiology "
            "consultations range from INR 900 to INR 1,500. Displayed fees cover the primary doctor "
            "evaluation and digital prescription, excluding diagnostic lab tests or procedures."
        ),
    ),
    PolicyDocument(
        doc_id="doc_04_insurance",
        topic="insurance-claim process",
        title="Insurance Claim Process",
        content=(
            "Cashless OPD coverage is supported at partner clinics for eligible corporate and retail "
            "health policies upon verifying the patient's insurance card at reception. For reimbursement "
            "claims, Practo provides itemized consultation invoices, diagnostic bills, and signed "
            "prescriptions in downloadable PDF format within 24 hours of visit completion. Patients "
            "must submit reimbursement packets to their insurer within 30 days of the consultation date. "
            "Co-payments and non-medical consumables remain payable directly at the clinic."
        ),
    ),
    PolicyDocument(
        doc_id="doc_05_prescriptions",
        topic="prescription-refill policy",
        title="Prescription Refill Policy",
        content=(
            "Patients managing stable chronic conditions such as hypertension or diabetes may request "
            "a digital prescription refill within 90 days of their last in-person evaluation. Refill "
            "requests are reviewed by the prescribing physician within 12 business hours and cannot "
            "exceed a 30-day medication supply per renewal. Controlled substances, antibiotics, and "
            "schedule-H1 drugs are strictly excluded from automated refills and require a fresh clinical "
            "assessment. No additional consultation fee is charged for approved routine chronic refills."
        ),
    ),
    PolicyDocument(
        doc_id="doc_06_labs",
        topic="lab-test turnaround times",
        title="Lab Test Turnaround Times",
        content=(
            "Routine blood panels such as complete blood count, lipid profile, and fasting glucose "
            "deliver verified digital reports within 12 to 24 hours of sample collection. Specialized "
            "hormone assays, thyroid panels, and HbA1c tests require 24 to 48 hours for pathologist "
            "sign-off. Microbiology cultures and biopsy histopathology studies typically take 3 to 5 "
            "working days due to incubation and review protocols. Critical abnormal values trigger an "
            "immediate phone alert to both the ordering physician and the patient."
        ),
    ),
    PolicyDocument(
        doc_id="doc_07_telemedicine",
        topic="telemedicine eligibility",
        title="Telemedicine Eligibility",
        content=(
            "Video consultations are eligible for non-urgent primary care, dermatology visual reviews, "
            "chronic disease follow-ups, and diagnostic report discussions across India. Patients must "
            "have a stable internet connection and upload prior medical records at least 30 minutes "
            "before the video session begins. Acute chest pain, severe pediatric distress, physical "
            "trauma, and procedures requiring palpation or imaging are ineligible for telemedicine and "
            "are redirected to in-clinic care. Telemedicine prescriptions carry the same legal validity "
            "under national Telemedicine Practice Guidelines."
        ),
    ),
    PolicyDocument(
        doc_id="doc_08_emergency",
        topic="emergency-visit protocol",
        title="Emergency Visit Protocol",
        content=(
            "Practo outpatient appointment slots are intended strictly for non-emergency scheduled care "
            "and must not be used for life-threatening symptoms. Patients experiencing chest pain, "
            "shortness of breath, sudden neurological deficits, or severe bleeding should immediately "
            "visit the nearest hospital emergency department or dial 108 or 112. If an urgent escalation "
            "occurs inside a partner clinic, the triage desk prioritizes immediate stabilization before "
            "booking or billing formalities. Emergency transfers are accompanied by a summary note from "
            "the attending clinician."
        ),
    ),
    PolicyDocument(
        doc_id="doc_09_privacy",
        topic="patient-data privacy policy",
        title="Patient Data Privacy Policy",
        content=(
            "All patient health records, consultation notes, and contact details are encrypted in "
            "transit and at rest in compliance with India's Digital Personal Data Protection standards. "
            "Support agents and clinic staff access only minimum necessary appointment metadata, and "
            "patient phone numbers are masked in operational logs. Medical records are never shared "
            "with third-party marketers or external insurers without explicit patient consent. Patients "
            "may request data export or deletion of non-statutory records via the privacy portal."
        ),
    ),
    PolicyDocument(
        doc_id="doc_10_followup",
        topic="follow-up-visit discount policy",
        title="Follow-Up Visit Discount Policy",
        content=(
            "Patients returning to the same specialist for the same clinical episode within 7 calendar "
            "days of a Completed consultation receive one complimentary follow-up visit. Follow-up "
            "appointments booked between 8 and 14 days after the initial visit qualify for a 50% "
            "discount on the standard specialty consultation fee. Appointments flagged with "
            "follow_up_required=True receive automated reminder notifications 48 hours before the "
            "7-day window expires. Discounts do not apply to No-Show bookings or unrelated complaints."
        ),
    ),
    PolicyDocument(
        doc_id="doc_11_second_opinion",
        topic="second-opinion process",
        title="Second Opinion Process",
        content=(
            "Patients seeking a specialist second opinion on surgery recommendations or complex "
            "diagnoses can submit prior imaging, lab reports, and discharge summaries through the "
            "Practo Second Opinion desk. A senior specialist in the relevant department reviews the "
            "compiled dossier and delivers a structured written evaluation or scheduled consultation "
            "within 48 hours. Second-opinion reviews are billed at the specialist's standard consultation "
            "rate and include one clarifying follow-up question within 5 days. Original physical films "
            "remain with the patient as digital uploads are preferred."
        ),
    ),
    PolicyDocument(
        doc_id="doc_12_home_visit",
        topic="home-visit eligibility",
        title="Home Visit Eligibility",
        content=(
            "Home-visit services—including phlebotomy sample collection, physiotherapy, and geriatric "
            "General Medicine checkups—are available within a 10-kilometer radius of partner clinics "
            "for elderly, post-operative, or mobility-impaired patients. Home visits operate daily "
            "from 7:00 AM to 8:00 PM and require booking at least 6 hours in advance. A convenience "
            "surcharge of INR 250 applies in addition to the standard consultation or lab test fee, "
            "waived for senior citizens aged 70 and above. Patients requiring sterile wound care or "
            "IV therapy must confirm clinician availability during booking."
        ),
    ),
]
