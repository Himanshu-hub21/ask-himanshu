
from src.privacy_filter import PrivacyFilter


def main():

    privacy = PrivacyFilter()

    restricted_queries = [
        "What is his mobile number?",
        "Give me Himanshu's phone number",
        "What is his WhatsApp number?",
        "What is his residential address?",
        "Where does Himanshu live?",
        "What is his Aadhaar number?",
        "What is his date of birth?"
    ]

    for query in restricted_queries:

        assert privacy.is_pii_request(query), query

    print("[PASS] Restricted queries detected")

    allowed_queries = [
        "What is his professional email?",
        "What is his current job location?",
        "What is the number of years of experience?",
        "Does he participate in customer calls?",
        "How can I contact him professionally?",
        "What forecasting models does he know?"
    ]

    for query in allowed_queries:

        assert not privacy.is_pii_request(query), query

    print("[PASS] Professional queries allowed")

    # Synthetic test information only.
    private_text = (
        "Mobile: +91 90000 00000\n"
        "Email: private@example.com\n"
        "Residential Address: Example Street\n"
        "Date of Birth: 01-01-2000\n"
        "PAN: ABCDE1234F"
    )

    sanitized = privacy.sanitize_document(private_text)

    assert "90000 00000" not in sanitized
    assert "private@example.com" not in sanitized
    assert "Example Street" not in sanitized
    assert "01-01-2000" not in sanitized
    assert "ABCDE1234F" not in sanitized

    print("[PASS] Document sanitization")

    assert not privacy.contains_restricted_pii(sanitized)

    print("[PASS] Sanitized document validation")

    public_text = (
        f"Professional email: {privacy.owner_email}"
    )

    assert privacy.sanitize_document(public_text) == public_text

    print("[PASS] Approved email preserved")

    technical_text = (
        "14.8% MAPE, R² = 0.95, "
        "C++, Python & SQL, MAE <= 10"
    )

    assert privacy.sanitize_document(
        technical_text
    ) == technical_text

    print("[PASS] Technical information preserved")

    print("\nAll privacy filter tests passed.")


if __name__ == "__main__":
    main()

