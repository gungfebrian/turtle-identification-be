# iOS Match Overlay Implementation

This guide describes the ADA Penyu frontend integration for the interactive match overlay.

The overlay is requested only after the user taps **Overlay** in a comparison row. It is not prefetched with the match request.

## Endpoint

```text
POST /api/v1/match/overlay
```

Required query parameters:

| Parameter | Value |
|---|---|
| `side` | `left` or `right`, matching the uploaded query crop |
| `candidate_individual_id` | Candidate turtle UUID from the match result |
| `candidate_side` | `left` or `right`, matching the candidate photo |
| `max_threads` | Integer from `1` to `256`; use `80` by default |

The request body is `multipart/form-data` with one part named `file`. The file must be the same cropped JPEG used for the original match request.

## Interaction flow

1. Run `/api/v1/match` or `/api/v1/match/pair` as usual.
2. Build the comparison grid from the query crop and each candidate photo URL.
3. When the user taps **Overlay**, show an indeterminate loading state for that row.
4. Upload the retained query JPEG to `/api/v1/match/overlay`.
5. Display the response as an image using aspect-fit and allow pinch zoom.
6. Cache the successful image for the current query capture and candidate row.

The backend response is raw PNG bytes. Do not decode it as JSON or expect a base64 wrapper.

For interactive keypoint-driven UI, use the companion endpoint:

```text
POST /api/v1/match/overlay/annotations
```

It accepts the same query parameters and JPEG multipart body, but returns JSON:

```json
{
  "version": 1,
  "side": "left",
  "candidate_individual_id": "e6ff265d-cd02-5ce2-a281-63bee4dddfcb",
  "candidate_side": "left",
  "annotations": [
    {
      "feature_id": "xfeat-1",
      "label": "xfeat_lighterglue_match",
      "score": 0.92,
      "query": {"x": 0.31, "y": 0.44},
      "candidate": {"x": 0.29, "y": 0.45}
    }
  ]
}
```

Coordinates are normalized to `0.0`–`1.0` relative to each square matcher image. The annotations are sorted by score and limited by `max_threads`.

## Swift request example

```swift
func loadOverlay(
    queryJPEG: Data,
    side: String,
    candidateID: UUID,
    candidateSide: String,
    baseURL: URL
) async throws -> UIImage {
    var components = URLComponents(
        url: baseURL.appendingPathComponent("api/v1/match/overlay"),
        resolvingAgainstBaseURL: false
    )!
    components.queryItems = [
        URLQueryItem(name: "side", value: side),
        URLQueryItem(name: "candidate_individual_id", value: candidateID.uuidString),
        URLQueryItem(name: "candidate_side", value: candidateSide),
        URLQueryItem(name: "max_threads", value: "80")
    ]

    let boundary = "Boundary-\(UUID().uuidString)"
    var request = URLRequest(url: components.url!)
    request.httpMethod = "POST"
    request.setValue("multipart/form-data; boundary=\(boundary)",
                     forHTTPHeaderField: "Content-Type")
    request.httpBody = makeMultipartBody(
        boundary: boundary,
        fieldName: "file",
        fileName: "query.jpg",
        contentType: "image/jpeg",
        data: queryJPEG
    )

    let (data, response) = try await URLSession.shared.data(for: request)
    guard let http = response as? HTTPURLResponse else {
        throw OverlayError.invalidResponse
    }
    guard http.statusCode == 200 else {
        throw OverlayError.server(statusCode: http.statusCode,
                                  detail: decodeDetail(data))
    }
    guard http.value(forHTTPHeaderField: "Content-Type")?.contains("image/png") == true,
          let image = UIImage(data: data) else {
        throw OverlayError.invalidImage
    }
    return image
}
```

`makeMultipartBody` should write the normal multipart boundaries, a `Content-Disposition` containing `name="file"` and `filename="query.jpg"`, the `Content-Type: image/jpeg` part header, the JPEG bytes, and the closing boundary.

## Image handling

- Retain the already cropped, translated, scaled, and rotated query JPEG from the capture flow.
- Do not crop, rotate, mirror, or otherwise transform it again before uploading.
- Keep the image square. The logical matching size is `512 × 512`, but the backend accepts larger physical JPEGs up to `2048 × 2048` and up to 10 MB.
- Preserve the same `side` value used to produce the query crop.
- The candidate image is fetched separately from its relative `photo_url`; prefix it with `API_BASE_URL`.

## SwiftUI display

Use a per-row state so opening one overlay does not block other candidate rows:

```swift
enum OverlayState {
    case idle
    case loading
    case loaded(UIImage)
    case failed(String)
}
```

Render the image with `scaledToFit()` inside a zoomable container. The PNG is a visual comparison containing the query image, candidate image, and colored XFeat match lines. Match lines are supporting evidence, not a confidence score.

Recommended user-facing states:

- `idle`: “Show overlay” button
- `loading`: progress indicator and disabled button
- `loaded`: overlay image with zoom controls
- `failed`: “Could not load overlay” with a retry button

## Cache key

Cache only successful PNG responses. The key must distinguish captures and candidate sides:

```text
overlay/{queryCaptureID}/{candidateIndividualID}/{candidateSide}
```

Do not key an overlay only by candidate ID and side. A different query capture produces a different overlay.

Clear the cache when the user starts a new capture flow or discards the current match result.

## Error handling

Error responses use JSON even though successful responses are PNG:

```json
{"detail":"Human-readable explanation"}
```

Suggested handling:

| Status | Frontend behavior |
|---:|---|
| `400` | Show a request-format error and allow retry |
| `404` | Candidate or requested side is unavailable; remove/disable that row |
| `422` | Reuse the original query crop and report invalid overlay input |
| `503` | Show “Identification service unavailable” and allow retry later |
| `500` | Show a generic retry message |
| `504` | Show a timeout message and allow retry |

For non-200 responses, parse `detail` only after checking that the response is JSON. Never attempt to initialize `UIImage` from an error body.

## Important constraints

- The candidate side is independent: a missing `left` photo must not fall back to `right`.
- The request is synchronous; show indeterminate progress rather than percentage progress.
- Repeated requests are safe. A retry may use the same cache key and replace the previous failed state.
- Keep the overlay endpoint image-only on success. Any future keypoint metadata belongs in a separate versioned annotations endpoint.
