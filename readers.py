"""Readers for engineering files, run in the harness's own container on bytes fetched from the task container.

The task container has no network and its tools are whatever the task ships. These readers do not depend on it: the
libraries are installed with the harness at build time (requirements.txt), and the harness fetches the file with
`read_file` (at most 10 MB per read) and parses it here.

- PDF: text by page (PyMuPDF), and pages rendered to PNG for models that take images.
- DXF: layers, entity counts, extents, texts, dimensions, block inserts (ezdxf).
- IFC: schema, entity counts, storeys, and the instances of one entity type with their property sets (ifcopenshell).

Every function returns text for the model, or raises ValueError with a message the model can act on.
"""

from __future__ import annotations

import collections
import asyncio
import base64
import json
import sys
import io
import os
import re

TEXT_LIMIT = 24_000
PDF_DEFAULT_PAGES = 5
IMAGE_MAX_PIXELS = 2200  # longest side of a rendered page


def inspect(path: str, data: bytes, pages: str = "", query: str = "") -> str:
  if len(data) > 10 * 1024 * 1024:
    raise ValueError("reader input exceeds 10 MiB")
  ext = os.path.splitext(path)[1].lower()
  if ext == ".pdf":
    return _clip(pdf_text(data, pages))
  if ext == ".dxf":
    return _clip(dxf_summary(data, query))
  if ext == ".ifc":
    return _clip(ifc_summary(data, query))
  raise ValueError(f"inspect_file reads .pdf, .dxf and .ifc; for {ext or 'this file'} use read_file or bash")


def _clip(text: str) -> str:
  if len(text) <= TEXT_LIMIT:
    return text
  return text[:TEXT_LIMIT] + f"\n[cut: {len(text) - TEXT_LIMIT} more characters; ask for fewer pages or a narrower query]"


def _page_numbers(spec: str, count: int) -> list[int]:
  """1-based page numbers from a spec such as "3", "2-5" or "1,4,7-9"; the first few pages when empty."""
  if len(spec) > 512:
    raise ValueError("page specification too long")
  if not spec.strip():
    return list(range(1, min(count, PDF_DEFAULT_PAGES) + 1))
  out: list[int] = []
  for part in spec.split(","):
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
    if not m:
      raise ValueError(f"pages must look like '3', '2-5' or '1,4,7-9', not {spec!r}")
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    if a < 1 or b < a:
      raise ValueError("invalid page range")
    for n in range(max(a, 1), min(b, count) + 1):
      if n not in out:
        out.append(n)
      if len(out) == 40:
        return out
  if not out:
    raise ValueError(f"the file has {count} page(s); none match {spec!r}")
  return out[:40]


def pdf_text(data: bytes, pages: str = "") -> str:
  import pymupdf

  doc = pymupdf.open(stream=data, filetype="pdf")
  lines = [f"PDF, {doc.page_count} page(s)."]
  for n in _page_numbers(pages, doc.page_count):
    page = doc[n - 1]
    text = page.get_text().strip()
    w, h = page.rect.width / 72, page.rect.height / 72
    lines.append(f"\n--- page {n} ({w:.1f} x {h:.1f} in, {len(page.get_images())} image(s)) ---")
    lines.append(text or "[no text on this page: it is a drawing or a scan; use view_page to look at it]")
  return "\n".join(lines)


def page_png(path: str, data: bytes, page: int = 1) -> tuple[str, bytes, str]:
  """(mime type, image bytes, a one-line label) for a PDF page or an image file."""
  if len(data) > 10 * 1024 * 1024:
    raise ValueError("reader input exceeds 10 MiB")
  ext = os.path.splitext(path)[1].lower()
  if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
      if im.width * im.height > 20_000_000:
        raise ValueError("image pixel budget exceeded")
      im.load()
      im.thumbnail((IMAGE_MAX_PIXELS, IMAGE_MAX_PIXELS))
      out = io.BytesIO()
      im.convert("RGB").save(out, format="PNG")
      return "image/png", out.getvalue(), os.path.basename(path)
  if ext != ".pdf":
    raise ValueError("view_page shows PDF pages and png, jpg, gif or webp images")
  import pymupdf

  doc = pymupdf.open(stream=data, filetype="pdf")
  if not 1 <= page <= doc.page_count:
    raise ValueError(f"the file has {doc.page_count} page(s); there is no page {page}")
  p = doc[page - 1]
  longest = max(p.rect.width, p.rect.height) or 1
  zoom = min(150 / 72, IMAGE_MAX_PIXELS / longest)
  pix = p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
  return "image/png", pix.tobytes("png"), f"{os.path.basename(path)} page {page} of {doc.page_count}"


def dxf_summary(data: bytes, query: str = "") -> str:
  import ezdxf
  from ezdxf import bbox, recover

  try:
    doc, _ = recover.read(io.BytesIO(data))
  except ezdxf.DXFStructureError as exc:
    raise ValueError(f"not a readable DXF file: {exc}") from exc
  msp = doc.modelspace()
  entities = list(msp)
  lines = [f"DXF {doc.dxfversion}, units code $INSUNITS={doc.header.get('$INSUNITS', 0)}, {len(entities)} entities in model space."]
  if query:
    chosen = [e for e in entities if e.dxf.get("layer", "0").lower() == query.lower()]
    lines.append(f"Layer {query!r}: {len(chosen)} entities.")
    for e in chosen[:80]:
      lines.append("  " + _dxf_line(e))
    if len(chosen) > 80:
      lines.append(f"  [{len(chosen) - 80} more]")
    return "\n".join(lines)
  # Text and dimension boxes are estimates, so the extents are of the drawn geometry only.
  drawn = [e for e in entities if e.dxftype() not in ("TEXT", "MTEXT", "DIMENSION", "ATTRIB", "ATTDEF")]
  if drawn and len(drawn) <= 50_000:
    box = bbox.extents(drawn, fast=True)
    if box.has_data:
      lines.append(
          f"Geometry extents (texts excluded): x {box.extmin.x:.3f} to {box.extmax.x:.3f},"
          f" y {box.extmin.y:.3f} to {box.extmax.y:.3f}."
      )
  by_layer = collections.Counter(e.dxf.get("layer", "0") for e in entities)
  by_type = collections.Counter(e.dxftype() for e in entities)
  lines.append("Layers (entities): " + ", ".join(f"{k} ({v})" for k, v in by_layer.most_common(60)))
  lines.append("Entity types: " + ", ".join(f"{k} ({v})" for k, v in by_type.most_common()))
  blocks = collections.Counter(e.dxf.name for e in entities if e.dxftype() == "INSERT")
  if blocks:
    lines.append("Block inserts: " + ", ".join(f"{k} ({v})" for k, v in blocks.most_common(40)))
  texts = [e for e in entities if e.dxftype() in ("TEXT", "MTEXT")]
  if texts:
    lines.append(f"Texts ({len(texts)}; first 60):")
    lines.extend("  " + _dxf_line(e) for e in texts[:60])
  dims = [e for e in entities if e.dxftype() == "DIMENSION"]
  if dims:
    lines.append(f"Dimensions ({len(dims)}; first 40):")
    lines.extend("  " + _dxf_line(e) for e in dims[:40])
  lines.append("Pass query=<layer name> to list the entities of one layer.")
  return "\n".join(lines)


def _dxf_line(e) -> str:
  kind, layer = e.dxftype(), e.dxf.get("layer", "0")
  def pt(v):
    return f"({v.x:.3f}, {v.y:.3f})"
  try:
    if kind == "TEXT":
      return f"TEXT [{layer}] at {pt(e.dxf.insert)}: {e.dxf.text!r}"
    if kind == "MTEXT":
      return f"MTEXT [{layer}] at {pt(e.dxf.insert)}: {e.plain_text()[:200]!r}"
    if kind == "DIMENSION":
      return f"DIMENSION [{layer}] measures {e.get_measurement():.4f}, text {e.dxf.get('text', '')!r}"
    if kind == "LINE":
      return f"LINE [{layer}] {pt(e.dxf.start)} to {pt(e.dxf.end)}"
    if kind == "CIRCLE":
      return f"CIRCLE [{layer}] centre {pt(e.dxf.center)} radius {e.dxf.radius:.3f}"
    if kind == "ARC":
      return f"ARC [{layer}] centre {pt(e.dxf.center)} radius {e.dxf.radius:.3f} from {e.dxf.start_angle:.1f} to {e.dxf.end_angle:.1f} deg"
    if kind == "LWPOLYLINE":
      pts = [f"({x:.3f}, {y:.3f})" for x, y, *_ in e.get_points()]
      shown = ", ".join(pts[:12]) + (f", ... {len(pts) - 12} more" if len(pts) > 12 else "")
      return f"LWPOLYLINE [{layer}] {'closed' if e.closed else 'open'}, {len(pts)} points: {shown}"
    if kind == "INSERT":
      return f"INSERT [{layer}] block {e.dxf.name!r} at {pt(e.dxf.insert)}"
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return f"{kind} [{layer}]"


def ifc_summary(data: bytes, query: str = "") -> str:
  import ifcopenshell
  import ifcopenshell.util.element as element

  text = data.decode("utf-8", errors="replace")
  if not text.lstrip().startswith("ISO-10303-21"):
    raise ValueError("not an IFC (STEP) file: it does not start with ISO-10303-21")
  try:
    model = ifcopenshell.file.from_string(text)
    schema = model.schema
  except Exception as exc:  # pylint: disable=broad-exception-caught
    raise ValueError(f"not a readable IFC (STEP) file: {str(exc)[:200]}") from exc
  if not schema:
    raise ValueError("not a readable IFC (STEP) file: no schema")
  if query:
    try:
      found = model.by_type(query)
    except RuntimeError as exc:
      raise ValueError(f"{query!r} is not an entity type of schema {model.schema}") from exc
    lines = [f"{query}: {len(found)} instance(s) in schema {model.schema}."]
    for e in found[:60]:
      info = e.get_info(recursive=False)
      head = f"- #{e.id()} {e.is_a()} GlobalId={info.get('GlobalId')} Name={info.get('Name')!r}"
      if info.get("ObjectType"):
        head += f" ObjectType={info.get('ObjectType')!r}"
      lines.append(head)
      try:
        psets = element.get_psets(e)
      except Exception:  # pylint: disable=broad-exception-caught
        psets = {}
      for name, props in list(psets.items())[:8]:
        shown = ", ".join(f"{k}={v!r}" for k, v in list(props.items())[:12] if k != "id")
        lines.append(f"    {name}: {shown}")
    if len(found) > 60:
      lines.append(f"[{len(found) - 60} more]")
    return "\n".join(lines)
  counts = collections.Counter(e.is_a() for e in model)
  lines = [f"IFC schema {model.schema}, {sum(counts.values())} entities."]
  products = {k: v for k, v in counts.items() if model.by_type(k) and model.by_type(k)[0].is_a("IfcProduct")}
  lines.append("Products: " + (", ".join(f"{k} ({v})" for k, v in sorted(products.items(), key=lambda kv: -kv[1])[:50]) or "none"))
  lines.append("All types (top 40): " + ", ".join(f"{k} ({v})" for k, v in counts.most_common(40)))
  for storey in model.by_type("IfcBuildingStorey"):
    lines.append(f"Storey {storey.Name!r}: elevation {storey.Elevation}")
  for unit in model.by_type("IfcSIUnit")[:8]:
    lines.append(f"Unit {unit.UnitType}: {(unit.Prefix or '')}{unit.Name}")
  lines.append("Pass query=<entity type>, such as IfcWall, to list its instances with their property sets.")
  return "\n".join(lines)


async def run_isolated(operation: str, path: str, data: bytes, *args, timeout: float = 60):
  """Killable parser subprocess with bounded input, output and POSIX resource limits.

  Resource containment only: this is NOT an OS security sandbox. Production must
  additionally isolate this process from credentials/network with its container policy.
  """
  if operation not in {"inspect", "page_png"} or len(data) > 10 * 1024 * 1024:
    raise ValueError("unsupported reader operation or oversized input")
  request = json.dumps([operation, path, base64.b64encode(data).decode(), args]).encode()
  proc = await asyncio.create_subprocess_exec(sys.executable, "-I", os.path.abspath(__file__),
      stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
      env={"PATH": os.environ.get("PATH", ""), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
  try:
    output, _ = await asyncio.wait_for(proc.communicate(request), timeout)
    if proc.returncode or len(output) > 12 * 1024 * 1024:
      raise ValueError("reader failed or exceeded resource limit")
    result = json.loads(output)
    if not result["ok"]:
      raise ValueError(result["error"])
    value = result["value"]
    if operation == "page_png":
      return value[0], base64.b64decode(value[1], validate=True), value[2]
    return value
  finally:
    if proc.returncode is None:
      proc.kill()
    await proc.wait()


if __name__ == "__main__":
  try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (45, 45))
    resource.setrlimit(resource.RLIMIT_AS, (2048 * 1024**2, 2048 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    request = sys.stdin.buffer.read(15 * 1024 * 1024 + 1)
    if len(request) > 15 * 1024 * 1024:
      raise ValueError("reader request exceeds budget")
    op, path, encoded, args = json.loads(request)
    if op not in {"inspect", "page_png"}:
      raise ValueError("unknown operation")
    value = globals()[op](path, base64.b64decode(encoded, validate=True), *args)
    if op == "page_png":
      value = [value[0], base64.b64encode(value[1]).decode(), value[2]]
    print(json.dumps({"ok": True, "value": value}))
  except Exception as exc:
    print(json.dumps({"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:300]}))
