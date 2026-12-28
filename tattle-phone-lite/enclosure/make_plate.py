"""Pack the case parts (no button caps) onto one 256 x 256 mm plate as a 3MF.

Each part stays a separate object, so Bambu Studio can still give each its own
settings (only the back needs supports). Run after `make`: python3 make_plate.py
"""
import os, re, struct, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PLATE = 256.0
GAP = 8.0
# (part, x of its left edge, y of its front edge) on the plate, mm
LAYOUT = [("back", 0, 0), ("front", 62 + GAP, 0), ("door", 2 * (62 + GAP), 0),
          ("speaker_cup", 2 * (62 + GAP), 70.7 + GAP)]


def read_stl(path):
    d = open(path, "rb").read()
    if d[:5] == b"solid" and b"facet" in d[:400]:
        v = [tuple(map(float, m.groups())) for m in re.finditer(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", d)]
    else:
        n = struct.unpack("<I", d[80:84])[0]
        v = []
        for i in range(n):
            o = 84 + i * 50 + 12
            v += [struct.unpack("<3f", d[o + 12 * k:o + 12 * k + 12]) for k in range(3)]
    return [v[i:i + 3] for i in range(0, len(v), 3)]


def mesh_xml(tris, dx, dy):
    mn = [min(p[i] for t in tris for p in t) for i in range(3)]
    idx, verts, faces = {}, [], []
    for t in tris:
        f = []
        for p in t:
            q = (round(p[0] - mn[0] + dx, 4), round(p[1] - mn[1] + dy, 4), round(p[2] - mn[2], 4))
            if q not in idx:
                idx[q] = len(verts); verts.append(q)
            f.append(idx[q])
        if len(set(f)) == 3:
            faces.append(f)
    vx = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in verts)
    fx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
    size = [max(p[i] for t in tris for p in t) - mn[i] for i in range(3)]
    return f"<mesh><vertices>{vx}</vertices><triangles>{fx}</triangles></mesh>", size


def main():
    objs, items = [], []
    off = (PLATE - (2 * (62 + GAP) + 49.1)) / 2  # centre the group on the plate
    for i, (name, x, y) in enumerate(LAYOUT, start=1):
        xml, size = mesh_xml(read_stl(os.path.join(HERE, "stl", name + ".stl")), x + off, y + (PLATE - 187.7) / 2)
        assert x + off + size[0] <= PLATE and y + size[1] <= PLATE, name + " is off the plate"
        objs.append(f'<object id="{i}" name="{name}" type="model">{xml}</object>')
        items.append(f'<item objectid="{i}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')
    out = os.path.join(HERE, "stl", "plate_case_no_buttons.3mf")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)
    print("wrote", os.path.relpath(out, HERE), f"({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    main()
