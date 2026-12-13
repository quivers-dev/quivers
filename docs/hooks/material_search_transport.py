"""Read Material's search index and sitemap as text.

A browser can download the index yet fail to read the temporary file backing
its XHR Blob. Reading the response as text avoids that extra step.
"""

import hashlib
import re

from jinja2 import pass_context
from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File


_BUNDLE = re.compile(r"assets/javascripts/bundle\.[a-f0-9]+\.min\.js")
_SEARCH = 'ze(new URL("search/search_index.json",Or.base))'
_SITEMAP = (
    'function kt(e){return En(new URL("sitemap.xml",e))'
    ".pipe(m(t=>ds(t,new URL(e))),ve(()=>$(new Map)),le())}"
)

# F is Material's Observable constructor. Aborting on unsubscribe retains the
# lifetime of the XHR observables this replaces.
_READ_TEXT = """function qvMaterialText(url) {
  return new F(subscriber => {
    const controller = new AbortController();
    fetch(url, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error(response.statusText || `HTTP ${response.status}`);
      return response.text();
    }).then(text => {
      subscriber.next(text);
      subscriber.complete();
    }, error => subscriber.error(error));
    return () => controller.abort();
  });
}
"""


def _patch(source: str) -> str:
    """Replace only the two callers that read search and sitemap responses."""
    if any(source.count(caller) != 1 for caller in (_SEARCH, _SITEMAP)):
        raise PluginError(
            "Material's search or sitemap loader changed. Review "
            "docs/hooks/material_search_transport.py before updating the theme."
        )

    # Preserve parsing and the existing RxJS sharing, sitemap fallback, and the
    # file:// search branch. Other Material XHR callers retain their own loader.
    patched = source.replace(
        _SEARCH,
        'qvMaterialText(new URL("search/search_index.json",Or.base)).pipe(m(JSON.parse),Z(1))',
    ).replace(
        _SITEMAP,
        _READ_TEXT + 'function kt(e){return qvMaterialText(new URL("sitemap.xml",e))'
        '.pipe(m(t=>new DOMParser().parseFromString(t,"text/xml")),Z(1),'
        "m(t=>ds(t,new URL(e))),ve(()=>$(new Map)),le())}",
    )
    return re.sub(r"(?m)^//# sourceMappingURL=.*$", "", patched)


def on_files(files, *, config):
    """Replace the theme's bundle with a content-addressed virtual asset."""
    bundles = [file for file in files if _BUNDLE.fullmatch(file.src_uri)]
    if len(bundles) != 1:
        raise PluginError(
            "Expected one Material JavaScript bundle for the Quivers search transport."
        )
    original = bundles[0]
    patched = _patch(original.content_string)
    digest = hashlib.sha256(patched.encode()).hexdigest()[:12]
    replacement = f"assets/javascripts/bundle.quivers-{digest}.min.js"
    config.extra["qv_material_bundle"] = original.src_uri, replacement
    files.remove(original)
    files.append(File.generated(config, replacement, content=patched))
    return files


def on_env(env, *, config, **_):
    """Use the replacement asset with Material's regular URL resolution."""
    original, replacement = config.extra["qv_material_bundle"]
    template, _, _ = env.loader.get_source(env, "base.html")
    if f"'{original}' | url" not in template:
        raise PluginError(
            "Material's bundle reference changed. Review the Quivers search transport hook."
        )
    default_url = env.filters["url"]

    @pass_context
    def asset_url(context, value):
        return default_url(context, replacement if value == original else value)

    env.filters["url"] = asset_url
    return env
