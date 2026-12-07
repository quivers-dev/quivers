local file = assert(io.open("_generated/evidence.json", "r"))
local manifest = pandoc.json.decode(file:read("*a"))
file:close()
assert(manifest.format == "qvr-document-manifest/v1")
local source = assert(io.open("report.qmd", "rb"))
local source_hash = pandoc.utils.sha1(source:read("*a"))
source:close()
assert(source_hash == manifest.source_sha1, "report.qmd changed after evidence staging")

function CodeBlock(block)
  if block.classes:includes("qvr-result") or block.classes:includes("{qvr-result}") then
    return {}
  end
end

function Span(span)
  if span.classes:includes("qvr-value") then
    local result = assert(manifest.results[span.attributes.ref], "missing verified result " .. span.attributes.ref)
    span.content = {pandoc.Str(result.display)}
    span.attributes["data-qvr-projection"] = result.id
    span.attributes["data-qvr-run"] = result.projection.run.record
    return span
  end
end
