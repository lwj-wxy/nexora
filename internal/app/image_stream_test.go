package app

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCloudImageStreamReturnsStructuredFailure(t *testing.T) {
	dataDir := filepath.Join(t.TempDir(), "data")
	store := NewStore(dataDir)
	t.Cleanup(func() { _ = store.Close() })
	server := &Server{store: store, cfg: Config{AuthKey: "fixture-key"}, dataDir: dataDir, callStarts: make(map[string]time.Time)}
	server.accountPool = newAccountPool(&server.cfg)
	server.logSvc = newLogService(dataDir)
	server.logSvc.store = store
	for _, edit := range []bool{false, true} {
		request := httptest.NewRequest(http.MethodPost, "/v1/images/generations",
			strings.NewReader(`{"prompt":"fixture","stream":true,"response_format":"b64_json","n":1}`))
		handler := server.handleV1ImagesGenerations
		if edit {
			var body bytes.Buffer
			form := multipart.NewWriter(&body)
			for field, value := range map[string]string{"prompt": "fixture", "stream": "true", "response_format": "b64_json", "n": "1"} {
				if err := form.WriteField(field, value); err != nil {
					t.Fatal(err)
				}
			}
			part, err := form.CreateFormFile("image", "fixture.gif")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := part.Write(testAnimatedGIF(t)); err != nil {
				t.Fatal(err)
			}
			if err := form.Close(); err != nil {
				t.Fatal(err)
			}
			request = httptest.NewRequest(http.MethodPost, "/v1/images/edits", &body)
			request.Header.Set("Content-Type", form.FormDataContentType())
			handler = server.handleV1ImagesEdits
		}
		request.Header.Set("Authorization", "Bearer fixture-key")
		recorder := httptest.NewRecorder()
		handler(recorder, request)
		if !strings.HasPrefix(recorder.Header().Get("Content-Type"), "text/event-stream") {
			t.Errorf("edit=%v: expected an SSE response, got %d %s", edit, recorder.Code, recorder.Body.String())
			continue
		}
		events := 0
		for _, line := range strings.Split(recorder.Body.String(), "\n") {
			data, ok := strings.CutPrefix(line, "data: ")
			if !ok {
				continue
			}
			var event struct{ Error *struct{ Code string } }
			if err := json.Unmarshal([]byte(data), &event); err != nil || event.Error == nil || event.Error.Code == "" {
				t.Errorf("edit=%v: expected structured error, got %s", edit, data)
			}
			events++
		}
		if events != 1 {
			t.Errorf("edit=%v: expected one terminal failure event, got %d", edit, events)
		}
	}
}

func TestCloudImageStreamEmitsCompletePictures(t *testing.T) {
	image := testAnimatedGIF(t)
	for _, eventType := range []string{"image_generation.completed", "image_edit.completed"} {
		t.Run(eventType, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			succeeded, err := streamImageSlots(recorder, context.Background(), "gpt-image-2", 1, 2, eventType,
				func() ([]upstreamImageResult, error) {
					return []upstreamImageResult{{Bytes: image}}, nil
				},
				func(result upstreamImageResult) (map[string]any, error) {
					return map[string]any{"b64_json": base64.StdEncoding.EncodeToString(result.Bytes)}, nil
				},
			)
			if err != nil || succeeded != 2 {
				t.Fatalf("succeeded=%d error=%v", succeeded, err)
			}
			count := 0
			for _, line := range strings.Split(recorder.Body.String(), "\n") {
				data, ok := strings.CutPrefix(line, "data: ")
				if !ok {
					continue
				}
				var event struct {
					Type string
					B64  string `json:"b64_json"`
				}
				if err := json.Unmarshal([]byte(data), &event); err != nil || event.Type != eventType {
					t.Fatalf("unexpected event %q", data)
				}
				decoded, err := base64.StdEncoding.DecodeString(event.B64)
				if err != nil || !bytes.Equal(decoded, image) {
					t.Fatal("invalid image bytes in completion event")
				}
				count++
			}
			if count != succeeded {
				t.Fatalf("received %d completion events for %d images", count, succeeded)
			}
		})
	}
}

func TestStreamImageSlotsContinuesAfterGenerationFailure(t *testing.T) {
	recorder := httptest.NewRecorder()
	attempts := 0
	firstFailure := errors.New("first slot failed")
	succeeded, err := streamImageSlots(recorder, context.Background(), "gpt-image-2", 1, 3, "",
		func() ([]upstreamImageResult, error) {
			attempts++
			if attempts == 1 {
				return nil, firstFailure
			}
			return []upstreamImageResult{{Bytes: []byte("image")}}, nil
		},
		func(upstreamImageResult) (map[string]any, error) {
			return map[string]any{"url": "/images/result.png"}, nil
		},
	)
	if succeeded != 2 || !errors.Is(err, firstFailure) || attempts != 3 {
		t.Fatalf("stream result: succeeded=%d err=%v attempts=%d", succeeded, err, attempts)
	}
	output := recorder.Body.String()
	if !strings.Contains(output, `"object":"image.generation.message"`) || !strings.Contains(output, `"index":0`) || strings.Count(output, `"object":"image.generation.result"`) != 2 || !strings.Contains(output, `"index":2`) {
		t.Fatalf("stream events = %s", output)
	}
}

func TestStreamImageSlotsStopsOnSaveFailure(t *testing.T) {
	recorder := httptest.NewRecorder()
	attempts := 0
	saveFailure := errors.New("disk full")
	succeeded, err := streamImageSlots(recorder, context.Background(), "gpt-image-2", 1, 3, "",
		func() ([]upstreamImageResult, error) {
			attempts++
			return []upstreamImageResult{{Bytes: []byte("image")}}, nil
		},
		func(upstreamImageResult) (map[string]any, error) {
			if attempts == 2 {
				return nil, saveFailure
			}
			return map[string]any{"url": "/images/result.png"}, nil
		},
	)
	if succeeded != 1 || !errors.Is(err, saveFailure) || attempts != 2 {
		t.Fatalf("stream result: succeeded=%d err=%v attempts=%d", succeeded, err, attempts)
	}
	output := recorder.Body.String()
	if strings.Count(output, `"object":"image.generation.result"`) != 1 || !strings.Contains(output, `"object":"image.generation.message"`) || strings.Contains(output, `"index":2`) {
		t.Fatalf("stream events = %s", output)
	}
}

func TestStreamImageSlotsIncludesUsage(t *testing.T) {
	recorder := httptest.NewRecorder()
	usage := map[string]any{"input_tokens": 1, "output_tokens": 2, "total_tokens": 3, "estimated": true}
	_, err := streamImageSlots(recorder, context.Background(), "gpt-image-2", 1, 1, "",
		func() ([]upstreamImageResult, error) {
			return []upstreamImageResult{{Bytes: []byte("image")}}, nil
		},
		func(upstreamImageResult) (map[string]any, error) {
			return map[string]any{"url": "/images/result.png"}, nil
		},
		func(upstreamImageResult) map[string]any { return usage },
	)
	if err != nil {
		t.Fatal(err)
	}
	if output := recorder.Body.String(); !strings.Contains(output, `"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}`) || !strings.Contains(output, `"usage_estimated":true`) || strings.Contains(output, `"usage":{"estimated"`) {
		t.Fatalf("stream usage missing: %s", output)
	}
}
