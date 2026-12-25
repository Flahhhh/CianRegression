from typing import Any
from pydantic import BaseModel, computed_field

cat_cols = ["flat_type", "user_trust_level", "has_garage", "from_developer", "has_3d_tour", "is_premium", "category",
            "material_type", "sale_type", "account_type", "is_complete", "is_apartments",
            "is_first_floor", "is_last_floor"]
num_cols = ["rooms_count", "total_area", "kitchen_area", "floor", "floors_total", "loggias_count", "build_year", "lat", "lng", "photos_count",
            "area_per_room", "floor_ratio", "dist_to_center"]


class CianObject(BaseModel):
    id: int = 1
    flat_type: str
    user_trust_level: str
    category: str

    material_type: str = "unknown"
    sale_type: str | None = None
    account_type: str | None = None

    has_garage: bool | None = False
    from_developer: bool | None = False
    has_3d_tour: bool | None = False
    is_premium: bool | None = False
    is_complete: bool | None = False
    is_apartments: bool | None = False

    rooms_count: float | None = None
    total_area: float | None = None
    kitchen_area: float | None = None
    loggias_count: int = 0
    build_year: int | None = None
    lat: float | None = None
    lng: float | None = None
    photos_count: int = 0

    floor: int
    floors_total: int

    @computed_field()
    @property
    def is_first_floor(self) -> bool: return self.floor == 1

    @computed_field()
    @property
    def is_last_floor(self) -> bool: return self.floors_total == self.floor

    @computed_field()
    @property
    def area_per_room(self) -> float | None:
        if self.rooms_count is not None and self.rooms_count > 0:
            return self.total_area / self.rooms_count
        
        return None

    @computed_field()
    @property
    def floor_ratio(self) -> float:
        if self.floors_total > 0:
            return self.floor / self.floors_total
        return None

    @computed_field()
    @property
    def dist_to_center(self) -> float:
        center_lat, center_lng = 48.7858, 44.7759
        return ((self.lat-center_lat)**2 + (self.lng - center_lng)**2) ** 0.5

    def model_post_init(self, __context: Any) -> None:
        if self.flat_type == "studio" and self.rooms_count is None:
            self.rooms_count = 1
