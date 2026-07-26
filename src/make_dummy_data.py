import argparse
import random
import pandas as pd

BILLING_SUBJECTS = [
    "Invoice not received", "Refund request", "Payment failed",
    "Charged twice", "GST/VAT invoice needed", "Subscription renewal issue"
]
BILLING_BODIES = [
    "I did not get my invoice for last month. Please resend it.",
    "My card was charged twice for the same order. Please fix it.",
    "Payment failed but money got deducted. Need help urgently.",
    "Please initiate a refund for my last transaction.",
    "Need GST invoice with company details for accounting.",
    "Renewal did not go through; account shows unpaid."
]

TECH_SUBJECTS = [
    "App crash", "API returns 500 error", "Login not working",
    "Website down", "Bug in dashboard", "Unable to reset password"
]
TECH_BODIES = [
    "The application crashes when I click submit. Getting error code 500.",
    "API returns 500 error on /login endpoint. Service seems down ASAP.",
    "I cannot login even with correct password. Please investigate.",
    "Password reset link is not working and shows invalid token.",
    "Website is down and not loading for multiple users. Critical outage.",
    "Dashboard graphs are blank after the recent update."
]

HR_SUBJECTS = [
    "Leave policy query", "Salary not credited", "Update bank details",
    "Offer letter request", "Relieving letter needed", "Attendance correction"
]
HR_BODIES = [
    "Please share the leave policy and how many casual leaves are allowed.",
    "My salary was not credited this month. Kindly check payroll status.",
    "I need to update my bank account details for salary.",
    "Requesting a copy of my offer letter and joining confirmation.",
    "Please provide my relieving letter for last working day.",
    "My attendance shows absent incorrectly; please correct it."
]

GENERAL_SUBJECTS = [
    "Working hours", "Office address", "Product information",
    "Contact details", "General query", "How to use the portal"
]
GENERAL_BODIES = [
    "What are your business hours and support timings?",
    "Please share your office address and location details.",
    "I want general information about your product features.",
    "How can I contact support by phone or email?",
    "I have a general query about your services and pricing plans.",
    "How do I use the portal to submit a request?"
]

def make_rows(n_per_class: int, seed: int = 42):
    random.seed(seed)
    rows = []

    def add_samples(category, subjects, bodies):
        for _ in range(n_per_class):
            subject = random.choice(subjects)
            body = random.choice(bodies)

            # Add slight variations to make data more realistic
            ticket_id = random.randint(1000, 9999)
            body2 = body + f" Ticket ID: TCK-{ticket_id}."
            rows.append({"subject": subject, "body": body2, "category": category})

    add_samples("Billing", BILLING_SUBJECTS, BILLING_BODIES)
    add_samples("Technical", TECH_SUBJECTS, TECH_BODIES)
    add_samples("HR", HR_SUBJECTS, HR_BODIES)
    add_samples("General", GENERAL_SUBJECTS, GENERAL_BODIES)

    random.shuffle(rows)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tickets.csv")
    ap.add_argument("--n", type=int, default=160, help="Total rows (multiple of 4 recommended).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n_per_class = max(5, args.n // 4)
    rows = make_rows(n_per_class=n_per_class, seed=args.seed)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Dummy dataset saved to: {args.out} | rows={len(df)}")
    print(df.head(5).to_string(index=False))

if __name__ == "__main__":
    main()