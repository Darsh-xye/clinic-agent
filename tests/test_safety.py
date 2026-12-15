import pytest

from clinic_agent.graph.safety import sounds_like_emergency


@pytest.mark.parametrize(
    "text",
    [
        "papa ko saans nahi aa rahi",
        "Saans lene mein dikkat ho rahi hai",
        "I can't breathe",
        "seene me dard ho raha hai",
        "my mother has chest pain",
        "lagta hai heart attack hai",
        "dadi behosh ho gayi",
        "he is unconscious",
        "bachche ko mirgi ka daura pada",
        "khoon beh raha hai ruk nahi raha",
        "accident ho gaya hai",
        "usne zeher kha liya",
        "पापा को सांस नहीं आ रही",
        "दादी बेहोश हो गई",
        "सीने में दर्द है",
    ],
)
def test_emergencies_are_caught(text):
    assert sounds_like_emergency(text)


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Sharma ki fees kitni hai?",
        "kal ke liye appointment chahiye",
        "clinic kab khulta hai",
        "I accidentally booked the wrong time",
        "sardi khansi hai, kaunsa doctor dekhega?",
        "क्लिनिक कहाँ है?",
    ],
)
def test_normal_questions_are_not_emergencies(text):
    assert not sounds_like_emergency(text)
