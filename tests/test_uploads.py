"""Files given to it: Word documents are read, and files that aren't text are refused instead of learned as noise."""
import io
import unittest
import zipfile

from opachi.datasets import import_dataset
from opachi.documents import DocumentError, extract
from opachi.model import LearningModel

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx(body, head=""):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("word/document.xml", f"{head}<w:document {NS}><w:body>{body}</w:body></w:document>")
    return out.getvalue()


def p(*runs):
    return "<w:p>" + "".join(f"<w:r><w:t>{r}</w:t></w:r>" for r in runs) + "</w:p>"


class TestUploads(unittest.TestCase):
    def test_a_word_document_is_read_and_answers(self):
        m = LearningModel(seed=0)
        data = docx(p("Home notes") + p("The gym member", "ship ends on 30 June 2027."))
        self.assertEqual(import_dataset(m, "notes.docx", data)["format"], "Word")
        self.assertIn("30 June 2027", m.respond("When does the gym membership end?", learn=False)[0])

    def test_table_rows_become_lines(self):
        row = f"<w:tbl><w:tr><w:tc>{p('Rent')}</w:tc><w:tc>{p('18,000 rupees')}</w:tc></w:tr></w:tbl>"
        self.assertEqual(extract("a.docx", docx(row)), "Rent: 18,000 rupees.")

    def test_files_that_are_not_text_teach_nothing(self):
        m = LearningModel(seed=0)
        for name, data in (("photo.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF" + bytes(range(256)) * 9),
                           ("old.doc", b"\xd0\xcf\x11\xe0" + bytes(400)), ("broken.docx", b"nope"),
                           ("empty.docx", docx("")), ("odd.docx", docx(p("x"), "<!DOCTYPE a>"))):
            with self.assertRaises(DocumentError, msg=name):
                import_dataset(m, name, data)
        self.assertEqual(m.knowledge, [])

    def test_text_in_other_languages_and_windows_text(self):
        self.assertEqual(extract("a.txt", "Grüße, हिन्दी".encode()), "Grüße, हिन्दी")
        self.assertEqual(extract("a.txt", "The rent is due.".encode("utf-16")), "The rent is due.")


if __name__ == "__main__":
    unittest.main()
