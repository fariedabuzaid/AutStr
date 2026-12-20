# Release announcements

One file per release, `vX.Y.Z.md`, written by the release agent
(`.github/workflows/prepare-release.yml`) and reviewed in the release PR. The
first line `# <title>` is the title; the rest is the body. When the release is
published, `.github/workflows/announce.yml` posts it in the "Announcements"
category of GitHub Discussions.
