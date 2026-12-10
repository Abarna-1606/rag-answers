from rag import NOT_FOUND, Index, answer, chunk_text, load_chunks

INDEX = Index(load_chunks("docs"))


def test_chunks_are_small_and_cover_text():
    text = "First sentence here. Second sentence here. Third sentence here. " * 10
    chunks = chunk_text(text, size=100)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_all_documents_loaded():
    sources = {c["source"] for c in INDEX.chunks}
    assert sources == {"admissions_fees.txt", "hostel_transport.txt", "exams_placements.txt"}


def test_fee_question_finds_fee_passage():
    r = answer("What is the annual tuition fee?", INDEX)
    assert "85,000" in r["answer"]
    assert r["passages"][0][1]["source"] == "admissions_fees.txt"


def test_hostel_question_cites_hostel_file():
    r = answer("When do the hostel gates close?", INDEX)
    assert "9 PM" in r["answer"]
    assert r["passages"][0][1]["source"] == "hostel_transport.txt"


def test_placement_question():
    r = answer("What was the highest package last year?", INDEX)
    assert "14 lakh" in r["answer"]


def test_question_not_in_documents():
    for q in ["Who won the football world cup in 2018?", "What is the capital of France?", "Is there a library on campus?"]:
        r = answer(q, INDEX)
        assert r["answer"] == NOT_FOUND
        assert r["passages"] == []


def test_attendance_question_matches_attend_in_text():
    r = answer("What is the attendance requirement?", INDEX)
    assert "75 percent" in r["answer"]
