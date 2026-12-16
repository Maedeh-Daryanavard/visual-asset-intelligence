"""Validate preference profile CRUD through real HTTP requests."""

from uuid import uuid4

import requests

BASE_URL = "http://127.0.0.1:8000"
TIMEOUT = 30


def main() -> None:
    """Run profile API integration checks."""

    profile_id = None

    payload = {
        "name": f"Temporary validation {uuid4()}",
        "preferences": [
            {
                "attribute_name": "ColorHarmony",
                "target": 0.9,
                "importance": 1.0,
            },
            {
                "attribute_name": "VividColor",
                "target": 0.3,
                "importance": 0.8,
            },
        ],
    }

    with requests.Session() as session:
        try:
            # 1. Initial profile count

            response = session.get(
                f"{BASE_URL}/profiles",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            initial_count = response.json()["total"]

            print(f"Initial profile count: {initial_count}")

            # 2. Create

            response = session.post(
                f"{BASE_URL}/profiles",
                json=payload,
                timeout=TIMEOUT,
            )

            assert response.status_code == 201, response.text

            created = response.json()
            profile_id = created["profile_id"]

            assert created["name"] == payload["name"]
            assert len(created["preferences"]) == 2

            print("PASS: Create profile")

            # 3. Retrieve

            response = session.get(
                f"{BASE_URL}/profiles/{profile_id}",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text
            retrieved = response.json()

            if retrieved != created:
                print("\nPROFILE RESPONSE DIFFERENCES")

                for key in sorted(set(created) | set(retrieved)):
                    if created.get(key) != retrieved.get(key):
                        print(f"\nField: {key}")
                        print(f"Created:   {created.get(key)}")
                        print(f"Retrieved: {retrieved.get(key)}")

            assert retrieved == created

            print("PASS: Retrieve profile")

            # 4. List and pagination

            response = session.get(
                f"{BASE_URL}/profiles",
                params={"limit": 1, "offset": 0},
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            result = response.json()

            assert result["total"] == initial_count + 1
            assert result["count"] == 1
            assert result["limit"] == 1
            assert result["offset"] == 0

            print("PASS: List profiles and pagination")

            # 5. Update

            updated_payload = {
                "name": "Updated validation profile",
                "preferences": [
                    {
                        "attribute_name": "Symmetry",
                        "target": 0.95,
                        "importance": 1.0,
                    }
                ],
            }

            response = session.put(
                f"{BASE_URL}/profiles/{profile_id}",
                json=updated_payload,
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text

            updated = response.json()

            assert updated["profile_id"] == profile_id
            assert updated["name"] == updated_payload["name"]
            assert updated["preferences"] == (updated_payload["preferences"])

            print("PASS: Update profile")

            # 6. Invalid preference target

            invalid_payload = {
                "name": "Invalid profile",
                "preferences": [
                    {
                        "attribute_name": "Light",
                        "target": 1.5,
                        "importance": 1.0,
                    }
                ],
            }

            response = session.post(
                f"{BASE_URL}/profiles",
                json=invalid_payload,
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Invalid target rejected")

            # 7. Duplicate attributes

            duplicate_payload = {
                "name": "Duplicate attributes",
                "preferences": [
                    payload["preferences"][0],
                    payload["preferences"][0],
                ],
            }

            response = session.post(
                f"{BASE_URL}/profiles",
                json=duplicate_payload,
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Duplicate attributes rejected")

            # 8. Invalid pagination

            response = session.get(
                f"{BASE_URL}/profiles",
                params={"limit": 0},
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Invalid pagination rejected")

            # 9. Invalid UUID

            response = session.get(
                f"{BASE_URL}/profiles/invalid-uuid",
                timeout=TIMEOUT,
            )

            assert response.status_code == 422, response.text

            print("PASS: Invalid UUID rejected")

            # 10. Unknown profile

            unknown_id = uuid4()

            response = session.get(
                f"{BASE_URL}/profiles/{unknown_id}",
                timeout=TIMEOUT,
            )

            assert response.status_code == 404, response.text

            print("PASS: Unknown profile handling")

            # 11. Delete

            response = session.delete(
                f"{BASE_URL}/profiles/{profile_id}",
                timeout=TIMEOUT,
            )

            assert response.status_code == 204, response.text
            assert not response.content

            print("PASS: Delete profile")

            # 12. Verify deletion

            response = session.get(
                f"{BASE_URL}/profiles/{profile_id}",
                timeout=TIMEOUT,
            )

            assert response.status_code == 404, response.text

            profile_id = None

            print("PASS: Deleted profile unavailable")

            # 13. Verify final database count

            response = session.get(
                f"{BASE_URL}/profiles",
                timeout=TIMEOUT,
            )

            assert response.status_code == 200, response.text
            assert response.json()["total"] == initial_count

            print("PASS: Original profile count restored")

            print("\nALL PROFILE API CHECKS PASSED")

        finally:
            if profile_id is not None:
                response = session.delete(
                    f"{BASE_URL}/profiles/{profile_id}",
                    timeout=TIMEOUT,
                )

                if response.status_code in {204, 404}:
                    print("Temporary profile cleaned up")
                else:
                    print(
                        "WARNING: Manual cleanup required:",
                        profile_id,
                    )


if __name__ == "__main__":
    main()
