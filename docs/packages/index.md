---
hide:
  - toc
  - navigation
  - edit
  - view
---

# Package index

<div id="qv-packages">
  <div data-filters>
    <label>Find a package
      <input type="search" placeholder="Name, module or publisher DID" autocomplete="off">
    </label>
    <label>Show
      <select>
        <option value="all">All packages</option>
        <option value="official">Official index</option>
        <option value="community">Community</option>
      </select>
    </label>
  </div>
  <div class="qv-progress">
    <span role="status" data-status>Reading grants from quivers.dev…</span>
    <button type="button" data-reload>Refresh</button>
  </div>
  <div data-results></div>
  <noscript>Enable JavaScript to browse live records, or use qvr search from a terminal.</noscript>
</div>

## How do I follow an import?

Open a version and select **Module graph**. The arrows point from each
module to the public modules it imports within the package. Choose a
module under **Center on** to see both its imports and the modules that
import it. Select a neighbor to follow the connection or the center to
read the source and its documentation.

The **Package graph** uses the same convention. Each outgoing arrow leads
to the minimum version a dependency declaration names. An incoming arrow
identifies the newest unyanked version of another package whose declaration
admits the selected version. These are direct dependencies. The set of
dependents can grow as the browser discovers more publishers.

## Which package am I installing?

The official index grants a short name to a package in a particular
publisher’s repository. Two publishers may use the same name. Thus a
community package appears under its publisher’s decentralized identifier
(DID) even when its name also appears in the official index.

The browser reads [public grants](../reference/qvr/packages.md#packages-on-atproto)
from `quivers.dev` and checks each publisher’s current records.
[Constellation](https://constellation.microcosm.blue/) and the atproto relay
identify other publishers. Discovery can lag behind a publication or deletion.
Select a version to read its documentation at the recorded source commit.

[Create a package](../reference/qvr/packages.md#create-a-project-and-add-dependencies)
or [publish a version](../reference/qvr/packages.md#packages-on-atproto).
The [CLI reference](../api/cli.md) lists the commands for installing and managing releases.
