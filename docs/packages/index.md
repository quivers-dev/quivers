---
description: Find QVR packages and workspaces, browse their dependencies, and read versioned documentation from the Quivers package index on AT Protocol.
social_title: Quivers Package Index
social_image: assets/quivers-index-og.png
social_image_alt: Quivers Package Index at index.quivers.dev.
hide:
  - toc
  - navigation
  - edit
  - view
---

# Package index

<div id="qv-packages">
  <nav class="qv-index-views" aria-label="Index views" data-index-views>
    <a href="?">Packages</a>
    <a href="?view=workspaces">Workspaces</a>
    <a href="?view=graph">Dependency graph</a>
    <a href="?view=publishers">Publishers</a>
    <a href="?view=manage">Publish</a>
    <a href="../" class="qv-return-docs">Quivers docs <span aria-hidden="true">↗</span></a>
  </nav>
  <div data-filters>
    <label><span data-search-label>Find a package</span>
      <span class="qv-query">
        <input type="search" placeholder="Package, module or publisher" autocomplete="off">
        <button type="button" data-clear hidden>Clear</button>
      </span>
    </label>
    <label data-scope-label>Scope
      <select data-scope>
        <option value="all">All packages</option>
        <option value="official">Official</option>
        <option value="community">Community</option>
      </select>
    </label>
    <label data-sort-label>Sort
      <select data-sort>
        <option value="recommended">Official first</option>
        <option value="used">Most dependents</option>
        <option value="name">Name</option>
      </select>
    </label>
  </div>
  <div class="qv-progress">
    <span role="status" data-status>Reading grants from quivers.dev…</span>
    <button type="button" data-reload>Refresh</button>
  </div>
  <div data-results></div>
  <nav class="qv-guide-links" aria-label="Package guides" data-catalog-help>
    <a href="../reference/qvr/packages/#create-a-project-and-add-dependencies">Use a package <span aria-hidden="true">→</span></a>
    <a href="../reference/qvr/packages/#publish-and-grant-a-name">Publish a package <span aria-hidden="true">→</span></a>
  </nav>
  <noscript>Enable JavaScript to browse live records, or use qvr search from a terminal.</noscript>
</div>
