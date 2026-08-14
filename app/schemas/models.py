from pydantic import BaseModel


class ModelComponentOut(BaseModel):
    status: str
    detail: str | None = None
    embedding_dim: int | None = None
    keypoints_detected: int | None = None


class ModelCheckOut(BaseModel):
    status: str
    device: str
    mega_descriptor: ModelComponentOut
    xfeat: ModelComponentOut
