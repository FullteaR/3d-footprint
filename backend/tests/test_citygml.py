"""Streaming a CityGML file: the features come out, the rest is let go."""
from __future__ import annotations

import io

from app.core import citygml

BUILDING = "{http://www.opengis.net/citygml/building/2.0}Building"
DOC = b"""<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0"
    xmlns:app="http://www.opengis.net/citygml/appearance/2.0"
    xmlns:bldg="http://www.opengis.net/citygml/building/2.0"
    xmlns:gml="http://www.opengis.net/gml">
  <app:appearanceMember><app:Appearance>
    <app:surfaceDataMember><app:ParameterizedTexture>
      <app:target uri="#p1"><app:TexCoordList>0 0 1 0 1 1 0 0</app:TexCoordList></app:target>
    </app:ParameterizedTexture></app:surfaceDataMember>
    <app:surfaceDataMember><app:ParameterizedTexture>
      <app:target uri="#p2"><app:TexCoordList>0 0 1 0 1 1 0 0</app:TexCoordList></app:target>
    </app:ParameterizedTexture></app:surfaceDataMember>
  </app:Appearance></app:appearanceMember>
  <core:cityObjectMember><bldg:Building gml:id="b1"><bldg:measuredHeight>9</bldg:measuredHeight></bldg:Building></core:cityObjectMember>
  <core:cityObjectMember><bldg:Building gml:id="b2"><bldg:measuredHeight>12</bldg:measuredHeight></bldg:Building></core:cityObjectMember>
</core:CityModel>"""


class _Response:
    def __init__(self, body):
        self.raw = type("Raw", (), {"read": io.BytesIO(body).read})()

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Session:
    def get(self, url, **kwargs):
        return _Response(DOC)


def test_the_texture_block_is_let_go_before_the_buildings_arrive(monkeypatch):
    """A textured model's texture coordinates are most of its file and sit in
    one block ahead of the buildings; held whole, they are what a parse
    worker's memory is spent on."""
    monkeypatch.setattr(citygml, "session", _Session)
    seen = []
    for building in citygml.stream_features("https://example.invalid/x.gml", BUILDING):
        seen.append((building.get("{http://www.opengis.net/gml}id"),
                     building[0].text))
        texture_data = building.getroottree().getroot()[0][0]      # app:Appearance
        assert all(len(member) == 0 for member in texture_data)
    assert seen == [("b1", "9"), ("b2", "12")]
