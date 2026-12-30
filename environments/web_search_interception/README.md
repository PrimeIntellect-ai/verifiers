# web-search-interception

Inspects a buffered Codex response, including provider-native web-search items,
and uses `@vf.stop` when the search material contains a chosen phrase.

Run against a model whose provider serves the Responses `web_search` tool (use
`--env.agent.harness.web-search live` to force live search instead of Codex's
default `cached` mode):

```bash
vf-run web_search_interception -m <model> --env.agent.harness.web-search live
```
