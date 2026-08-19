from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class DomainError(Exception):
    """Base class for domain errors mapped to HTTP responses."""


class IndividualNotFoundError(DomainError):
    pass


class DuplicateIndividualError(DomainError):
    pass


class DuplicateProfileCodeError(DomainError):
    pass


class LogNotFoundError(DomainError):
    pass


class DuplicateLogError(DomainError):
    pass


class MarkingNotFoundError(DomainError):
    pass


class PhotoNotFoundError(DomainError):
    pass


class InvalidImageError(DomainError):
    pass


class ImageTooLargeError(DomainError):
    pass


class EmptyGalleryError(DomainError):
    pass


class CalibratorNotConfiguredError(DomainError):
    pass


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(IndividualNotFoundError)
    async def individual_not_found_handler(
        _request: Request, _exc: IndividualNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Individual not found"})

    @app.exception_handler(PhotoNotFoundError)
    async def photo_not_found_handler(_request: Request, _exc: PhotoNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Photo not found"})

    @app.exception_handler(DuplicateIndividualError)
    async def duplicate_individual_handler(
        _request: Request, _exc: DuplicateIndividualError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "Individual already exists"})

    @app.exception_handler(DuplicateProfileCodeError)
    async def duplicate_profile_code_handler(
        _request: Request, _exc: DuplicateProfileCodeError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "Profile code already exists"})

    @app.exception_handler(LogNotFoundError)
    async def log_not_found_handler(_request: Request, _exc: LogNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Log not found"})

    @app.exception_handler(DuplicateLogError)
    async def duplicate_log_handler(_request: Request, _exc: DuplicateLogError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "Log already exists"})

    @app.exception_handler(MarkingNotFoundError)
    async def marking_not_found_handler(
        _request: Request, _exc: MarkingNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Marking not found"})

    @app.exception_handler(InvalidImageError)
    async def invalid_image_handler(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc) or "Invalid image"})

    @app.exception_handler(EmptyGalleryError)
    async def empty_gallery_handler(_request: Request, _exc: EmptyGalleryError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "Gallery is empty; index photos first"})

    @app.exception_handler(CalibratorNotConfiguredError)
    async def calibrator_not_configured_handler(
        _request: Request, exc: CalibratorNotConfiguredError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc) or "Calibrators not configured"},
        )

    @app.exception_handler(ImageTooLargeError)
    async def image_too_large_handler(_request: Request, exc: ImageTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc) or "Image too large"})

    @app.exception_handler(DomainError)
    async def domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc) or "Domain error"})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )
