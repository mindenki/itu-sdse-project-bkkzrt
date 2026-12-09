package tests

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"dagger/vial-pipeline/azure"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore/to"
	"github.com/Azure/azure-sdk-for-go/sdk/resourcemanager/appcontainers/armappcontainers/v3"
)

func TestGitHubOIDCToken(t *testing.T) {
	t.Run("returns token with Azure audience and bearer authorization", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
			if request.URL.Query().Get("audience") != azure.TokenAudience {
				t.Errorf("audience = %q, want %q", request.URL.Query().Get("audience"), azure.TokenAudience)
			}
			if request.Header.Get("Authorization") != "Bearer request-token" {
				t.Errorf("authorization = %q", request.Header.Get("Authorization"))
			}
			_, _ = w.Write([]byte(`{"value":"github-oidc-token"}`))
		}))
		defer server.Close()

		got, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token")
		if err != nil {
			t.Fatalf("GitHubOIDCToken() error = %v", err)
		}
		if got != "github-oidc-token" {
			t.Errorf("GitHubOIDCToken() = %q, want github-oidc-token", got)
		}
	})

	for _, tt := range []struct {
		name string
		body string
	}{
		{name: "missing token", body: `{}`},
		{name: "invalid JSON", body: `{`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(tt.body))
			}))
			defer server.Close()

			if _, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token"); err == nil {
				t.Error("GitHubOIDCToken() error = nil, want error")
			}
		})
	}

	t.Run("reports a failed GitHub response", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "not allowed", http.StatusUnauthorized)
		}))
		defer server.Close()

		if _, err := azure.GitHubOIDCToken(context.Background(), server.Client(), server.URL, "request-token"); err == nil {
			t.Error("GitHubOIDCToken() error = nil, want error")
		}
	})
}

func TestUpdateForImage(t *testing.T) {
	current := armappcontainers.ContainerApp{
		Properties: &armappcontainers.ContainerAppProperties{
			Configuration: &armappcontainers.Configuration{
				Ingress: &armappcontainers.Ingress{TargetPort: to.Ptr(int32(5001))},
			},
			Template: &armappcontainers.Template{
				Containers: []*armappcontainers.Container{{Image: to.Ptr("old-image")}},
			},
		},
	}

	updated, err := azure.UpdateForImage(current, "new-image", 5001)
	if err != nil {
		t.Fatalf("UpdateForImage() error = %v", err)
	}
	if *updated.Properties.Template.Containers[0].Image != "new-image" {
		t.Errorf("image = %q, want new-image", *updated.Properties.Template.Containers[0].Image)
	}
	if *updated.Properties.Configuration.Ingress.TargetPort != 5001 {
		t.Errorf("target port = %d, want 5001", *updated.Properties.Configuration.Ingress.TargetPort)
	}
}

func TestUpdateForImageRejectsIncompleteApp(t *testing.T) {
	for _, app := range []armappcontainers.ContainerApp{
		{},
		{Properties: &armappcontainers.ContainerAppProperties{Template: &armappcontainers.Template{}}},
		{Properties: &armappcontainers.ContainerAppProperties{Template: &armappcontainers.Template{Containers: []*armappcontainers.Container{{}}}}},
	} {
		if _, err := azure.UpdateForImage(app, "new-image", 5001); err == nil {
			t.Error("UpdateForImage() error = nil, want error")
		}
	}
}

func TestURL(t *testing.T) {
	app := armappcontainers.ContainerApp{
		Properties: &armappcontainers.ContainerAppProperties{
			Configuration: &armappcontainers.Configuration{
				Ingress: &armappcontainers.Ingress{Fqdn: to.Ptr(" service.example.com ")},
			},
		},
	}

	got, err := azure.URL(app)
	if err != nil {
		t.Fatalf("URL() error = %v", err)
	}
	if got != "https://service.example.com" {
		t.Errorf("URL() = %q, want https://service.example.com", got)
	}

	if _, err := azure.URL(armappcontainers.ContainerApp{}); err == nil {
		t.Error("URL() error = nil, want error for app without ingress FQDN")
	}
}
