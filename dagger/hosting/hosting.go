// Package hosting publishes the serving image to the GitHub Container Registry (GHCR)
// and deploys it to Azure Container Apps.
//
// The push logs in with the workflow's own GITHUB_TOKEN. The image is public, so Azure
// pulls it without credentials. The Azure resources are created once by hand (see
// infra/azure/README.md). The pipeline has no password for Azure: it authenticates as
// the managed identity bkk-zrt-github with an OIDC token that GitHub issues to the
// workflow run. Azure accepts those tokens only from runs on main (a federated
// credential on the identity).
package hosting

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"dagger/vial-pipeline/azure"
	"dagger/vial-pipeline/config"
	"dagger/vial-pipeline/internal/dagger"
	"dagger/vial-pipeline/serving"
	"dagger/vial-pipeline/smoke"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore"
	"github.com/Azure/azure-sdk-for-go/sdk/resourcemanager/appcontainers/armappcontainers/v3"
)

// Where to push the serving image, and how to log in
type Registry struct {
	// Image repository, e.g. ghcr.io/mindenki/itu-sdse-project-bkkzrt/model-serve
	Repository string
	// Image tag, e.g. sha-<commit>
	Tag string
	// Login for the push (in GitHub Actions: github.actor and GITHUB_TOKEN)
	Username string
	Password *dagger.Secret
}

// Where to deploy, and how to log in to Azure
type Target struct {
	// Resource group that holds the Container App
	ResourceGroup string
	// Name of the Container App
	ContainerApp string
	// The managed identity the pipeline logs in as
	TenantID       string
	SubscriptionID string
	ClientID       string
	// GitHub's endpoint for this run's OIDC token, and the bearer token to call it
	OidcRequestURL   *dagger.Secret
	OidcRequestToken *dagger.Secret
}

// Build the serving image (linux/amd64) for a model, smoke-test it and push it to the
// registry. Returns the pushed image as repository@digest (the form Container Apps
// accepts).
func Publish(
	ctx context.Context, r Registry, source, model *dagger.Directory, baseline *dagger.File,
	testImages *dagger.Directory,
) (string, error) {
	image := serving.Image(source, model, baseline, "linux/amd64")
	report, err := smoke.TestImage(ctx, image, testImages)
	if err != nil {
		return "", fmt.Errorf("smoke test failed, image not published: %w", err)
	}
	fmt.Println(report)

	host, _, _ := strings.Cut(r.Repository, "/")
	ref := r.Repository + ":" + r.Tag
	pushed, err := image.
		WithRegistryAuth(host, r.Username, r.Password).
		Publish(ctx, ref)
	if err != nil {
		return "", fmt.Errorf("push to %s failed: %w", host, err)
	}
	fmt.Printf("Pushed %s as %s\n", ref, pushed)

	// Deploy by digest only: Container Apps rejects repo:tag@digest (what the push returns)
	// with "Failed to map artifact version to a build request"
	_, digest, ok := strings.Cut(pushed, "@")
	if !ok {
		return "", fmt.Errorf("push of %s returned no digest: %s", ref, pushed)
	}
	return r.Repository + "@" + digest, nil
}

// Point the Container App at the image, then verify the deployment: wait until the app
// serves modelVersion and smoke-test it. Returns the app's public URL.
func Deploy(
	ctx context.Context, t Target, image, modelVersion string, testImages *dagger.Directory,
) (string, error) {
	cred, err := credential(t)
	if err != nil {
		return "", fmt.Errorf("create azure credential: %w", err)
	}
	client, err := armappcontainers.NewContainerAppsClient(t.SubscriptionID, cred, nil)
	if err != nil {
		return "", fmt.Errorf("create container apps client: %w", err)
	}

	// Start from the current app, so env vars, resources and probes are kept
	current, err := client.Get(ctx, t.ResourceGroup, t.ContainerApp, nil)
	if err != nil {
		return "", fmt.Errorf("get container app %s: %w", t.ContainerApp, err)
	}
	update, err := azure.UpdateForImage(current.ContainerApp, image, int32(config.ServingPort))
	if err != nil {
		return "", fmt.Errorf("container app %s: %w", t.ContainerApp, err)
	}
	poller, err := client.BeginUpdate(ctx, t.ResourceGroup, t.ContainerApp, update, nil)
	if err != nil {
		return "", fmt.Errorf("start update for container app %s: %w", t.ContainerApp, err)
	}
	updated, err := poller.PollUntilDone(ctx, nil)
	if err != nil {
		if strings.Contains(err.Error(), "Authentication failed when pulling") {
			return "", fmt.Errorf("update container app %s: Azure could not pull %s; the package "+
				"must be public (GitHub → Packages → model-serve → Package settings → Change "+
				"visibility): %w", t.ContainerApp, image, err)
		}
		return "", fmt.Errorf("update container app %s: %w", t.ContainerApp, err)
	}
	appURL, err := azure.URL(updated.ContainerApp)
	if err != nil {
		return "", fmt.Errorf("container app %s: %w", t.ContainerApp, err)
	}
	fmt.Printf("Deployed %s to %s\n", image, appURL)

	report, err := smoke.TestURL(ctx, appURL, testImages, modelVersion)
	if err != nil {
		return "", fmt.Errorf("deployed %s to %s, but the app is not serving it correctly "+
			"(logs: az containerapp logs show -g %s -n %s): %w",
			image, appURL, t.ResourceGroup, t.ContainerApp, err)
	}
	fmt.Println(report)
	return appURL, nil
}

// The managed identity's credential, fed with GitHub OIDC tokens of this workflow run
func credential(t Target) (azcore.TokenCredential, error) {
	return azure.Credential(t.TenantID, t.ClientID, func(ctx context.Context) (string, error) {
		requestURL, err := t.OidcRequestURL.Plaintext(ctx)
		if err != nil {
			return "", fmt.Errorf("read OIDC request URL: %w", err)
		}
		requestToken, err := t.OidcRequestToken.Plaintext(ctx)
		if err != nil {
			return "", fmt.Errorf("read OIDC request token: %w", err)
		}
		return azure.GitHubOIDCToken(ctx, http.DefaultClient, requestURL, requestToken)
	})
}
