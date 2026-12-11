"""Unit tests for readers.py on files made here. Run: <venv>/bin/python tests/test_readers.py"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import readers  # noqa: E402


def make_pdf():
    import pymupdf
    doc = pymupdf.open()
    for n in range(1, 4):
        page = doc.new_page(width=792, height=612)
        page.insert_text((72, 72), f"SHEET E-{n}00  FEEDER SCHEDULE  480 V  page {n}")
    doc.new_page()  # a page with no text
    return doc.tobytes()


def make_dxf():
    import ezdxf
    doc = ezdxf.new("R2018")
    doc.layers.add("WALLS"); doc.layers.add("NOTES")
    msp = doc.modelspace()
    msp.add_line((0, 0), (10, 0), dxfattribs={"layer": "WALLS"})
    msp.add_line((10, 0), (10, 5), dxfattribs={"layer": "WALLS"})
    msp.add_lwpolyline([(0, 0), (4, 0), (4, 3)], close=True, dxfattribs={"layer": "WALLS"})
    msp.add_circle((2, 2), 0.5, dxfattribs={"layer": "NOTES"})
    msp.add_text("PUMP P-101", dxfattribs={"layer": "NOTES", "insert": (1, 1)})
    out = io.StringIO(); doc.write(out)
    return out.getvalue().encode()


def make_ifc():
    import ifcopenshell
    import ifcopenshell.guid
    f = ifcopenshell.file(schema="IFC4")
    f.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name="Demo")
    f.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.new(), Name="Level 1", Elevation=3.5)
    for name in ("W-01", "W-02"):
        f.create_entity("IfcWall", GlobalId=ifcopenshell.guid.new(), Name=name)
    return f.to_string().encode()


def test_pdf_text_pages_and_empty_page():
    data = make_pdf()
    text = readers.inspect("a.pdf", data)
    assert "PDF, 4 page(s)." in text and "SHEET E-100" in text and "SHEET E-300" in text
    assert "use view_page" in text  # page 4 has no text
    only = readers.inspect("a.pdf", data, pages="2")
    assert "SHEET E-200" in only and "SHEET E-100" not in only
    for bad in ("x", "9"):
        try:
            readers.inspect("a.pdf", data, pages=bad); raise AssertionError("accepted " + bad)
        except ValueError:
            pass


def test_pdf_page_renders_to_png():
    mime, image, label = readers.page_png("plan.pdf", make_pdf(), 2)
    assert mime == "image/png" and image[:8] == b"\x89PNG\r\n\x1a\n" and label == "plan.pdf page 2 of 4"
    import pymupdf
    pix = pymupdf.Pixmap(image)
    assert max(pix.width, pix.height) <= readers.IMAGE_MAX_PIXELS and min(pix.width, pix.height) > 500
    try:
        readers.page_png("plan.pdf", make_pdf(), 9); raise AssertionError("page 9 accepted")
    except ValueError:
        pass


def test_dxf_summary_and_layer_query():
    data = make_dxf()
    text = readers.inspect("plan.dxf", data)
    assert "5 entities in model space" in text and "WALLS (3)" in text and "NOTES (2)" in text
    assert "Geometry extents (texts excluded): x 0.000 to 10.000, y 0.000 to 5.000." in text, text
    assert "'PUMP P-101'" in text and "LINE (2)" in text
    walls = readers.inspect("plan.dxf", data, query="walls")
    assert "Layer 'walls': 3 entities" in walls and "(10.000, 0.000) to (10.000, 5.000)" in walls and "closed, 3 points" in walls
    try:
        readers.inspect("plan.dxf", b"this is not dxf"); raise AssertionError("garbage accepted")
    except ValueError:
        pass


def test_ifc_summary_and_type_query():
    data = make_ifc()
    text = readers.inspect("model.ifc", data)
    assert "IFC schema IFC4" in text and "IfcWall (2)" in text and "Storey 'Level 1': elevation 3.5" in text
    walls = readers.inspect("model.ifc", data, query="IfcWall")
    assert "IfcWall: 2 instance(s)" in walls and "Name='W-01'" in walls and "Name='W-02'" in walls
    for bad_call in (lambda: readers.inspect("model.ifc", data, query="IfcNotAThing"), lambda: readers.inspect("model.ifc", b"garbage")):
        try:
            bad_call(); raise AssertionError("bad input accepted")
        except ValueError:
            pass


def test_other_types_are_refused_with_a_hint():
    try:
        readers.inspect("a.csv", b"x"); raise AssertionError("csv accepted")
    except ValueError as exc:
        assert "read_file or bash" in str(exc)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1; print("FAIL", name, "-", type(exc).__name__, str(exc)[:500])
    print(f"{'FAILED' if failed else 'passed'}: {failed} failure(s)")
    sys.exit(1 if failed else 0)
