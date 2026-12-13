import { AtprotoDohHandleResolver, BrowserOAuthClient } from "@atproto/oauth-client-browser";
import { METADATA, PROFILE } from "./catalog.js";
import { recordEditScope } from "./record-edit.js";

export const METADATA_URL = "https://quivers.dev/packages/client-metadata.json";

function clientIdentifier(location) {
    if (!["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) return METADATA_URL;
    return "http://localhost?" + new URLSearchParams({
        redirect_uri: location.origin + location.pathname, scope: recordEditScope(new Set([PROFILE, METADATA])),
    });
}

let boot;
export function profileOAuth() {
    boot ??= BrowserOAuthClient.load({
        clientId: clientIdentifier(location),
        responseMode: "fragment",
        handleResolver: new AtprotoDohHandleResolver({ dohEndpoint: "https://dns.google/resolve" }),
    }).then(async client => {
        let restored, error;
        try { restored = await client.init(); }
        catch (problem) {
            error = problem;
            // Canceling an edit grant can leave a valid identity-only session.
            restored = await client.initRestore().catch(() => undefined);
        }
        return { client, restored, error };
    }).catch(error => { boot = undefined; throw error; });
    return boot;
}
