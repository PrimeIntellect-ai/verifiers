import { Agent as HttpAgent, request as httpRequest } from "node:http";
import { Agent as HttpsAgent, request as httpsRequest } from "node:https";

const httpAgent = new HttpAgent({ keepAlive: true, noDelay: true });
const httpsAgent = new HttpsAgent({ keepAlive: true, noDelay: true });

// Native fetch has a 300s header deadline; the host answers after executing B's
// tool, so the rollout and tool deadlines must own the wait instead.
export const postGate = (url, secret, payload) => {
  const attempt = (retrying) =>
    new Promise((resolve, reject) => {
      const isHttps = url.startsWith("https:");
      const request = (isHttps ? httpsRequest : httpRequest)(
        url,
        {
          method: "POST",
          agent: isHttps ? httpsAgent : httpAgent,
          headers: {
            Authorization: `Bearer ${secret}`,
            "Content-Type": "application/json",
          },
        },
        (response) => {
          const chunks = [];
          response.on("data", (chunk) => chunks.push(chunk));
          response.on("error", reject);
          response.on("end", () => {
            if (response.statusCode < 200 || response.statusCode >= 300) {
              reject(new Error(`tool gate returned HTTP ${response.statusCode}`));
              return;
            }
            try {
              resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
            } catch (error) {
              reject(error);
            }
          });
        },
      );
      request.on("error", (error) => {
        if (!retrying && request.reusedSocket) {
          resolve(attempt(true));
          return;
        }
        reject(error);
      });
      request.end(JSON.stringify(payload));
    });
  return attempt(false);
};
