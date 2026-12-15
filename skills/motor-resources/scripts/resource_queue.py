# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Owner-bound shared queue. First use offers browser confirmation; later calls renew automatically."""
import argparse, json, os, socket, sys, urllib.error
from queue_auth import AccessError, Client

SESSION_ENV_VARS = (
    "MINDIE_SESSION_ID",
    "REMOTE_DEV_SESSION_ID",
)

HOST_SESSION_ENV_VARS = {
    "agy": ("ANTIGRAVITY_CONVERSATION_ID", "AGY_CONVERSATION_ID"),
    "cursor": ("CURSOR_CONVERSATION_ID", "CURSOR_SESSION_ID"),
    "cc": ("CLAUDE_SESSION_ID",),
    "codex": ("CODEX_THREAD_ID",),
}


def default_session_id():
    mindie_session = os.environ.get("MINDIE_SESSION_ID", "").strip()
    if mindie_session:
        return mindie_session
    host = os.environ.get("MINDIE_HOST", "").strip().lower()
    if not host:
        if os.environ.get("CODEX_THREAD_ID"):
            host = "codex"
        elif os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or os.environ.get("AGY_CONVERSATION_ID"):
            host = "agy"
        elif os.environ.get("CURSOR_CONVERSATION_ID") or os.environ.get("CURSOR_SESSION_ID"):
            host = "cursor"
        elif os.environ.get("CLAUDE_SESSION_ID"):
            host = "cc"
    for key in HOST_SESSION_ENV_VARS.get(host, ()):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    for key in SESSION_ENV_VARS:
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["connect", "status", "submit", "claim", "end", "cancel"])
    p.add_argument("--url")
    p.add_argument("--request-id")
    p.add_argument("--purpose")
    p.add_argument("--namespace", default="")
    p.add_argument("--minutes", type=int, default=60)
    p.add_argument("--session-id", default=default_session_id())
    p.add_argument("--label", default=socket.gethostname()[:80])
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--idempotency-key")
    p.add_argument("--note")
    p.add_argument("--handoff-confirmed", action="store_true")
    args = p.parse_args()
    if args.wait < 0 or args.wait > 300:
        p.error("--wait must be 0-300 seconds")
    if args.action == "submit" and (not args.purpose or not args.session_id or not args.idempotency_key):
        p.error("submit needs --purpose, actual --session-id and a stable --idempotency-key")
    if args.action in ("claim", "end", "cancel") and not args.request_id:
        p.error("operation needs --request-id")
    mutation = False
    token = None
    client = None
    try:
        client = Client(args.url)
        if not os.environ.get("MOTOR_QUEUE_TOKEN_FILE") and not args.session_id:
            p.error(
                "first connection needs actual --session-id (or a host session env var: "
                + ", ".join(SESSION_ENV_VARS)
                + ")"
            )
        token, pending = client.access(args.label, args.session_id or "", args.wait)
        if pending:
            print(json.dumps(pending, ensure_ascii=False))
            return 4
        if args.action == "connect":
            owner = client.call("/api/me", token=token)["user"]
            print(json.dumps({"connected": True, "portal": client.url, "owner": owner["username"]}))
            return 0
        path = "/api/state"
        data = None
        idem = None
        if args.action == "submit":
            path = "/api/requests"
            idem = args.idempotency_key
            data = {
                "purpose": args.purpose,
                "namespace": args.namespace,
                "minutes": args.minutes,
                "session_id": args.session_id,
            }
        elif args.action != "status":
            path = "/api/requests/" + args.request_id + "/" + args.action
            data = {"note": args.note or "", "handoff_confirmed": args.handoff_confirmed}
        mutation = data is not None
        print(json.dumps(client.call(path, data, token, idem), ensure_ascii=False))
        return 0
    except AccessError as error:
        if error.code == 401 and client and token and not os.environ.get("MOTOR_QUEUE_TOKEN_FILE"):
            client.invalidate(token)
        print(json.dumps(error.data, ensure_ascii=False))
        return 2
    except (TimeoutError, urllib.error.URLError):
        print(
            json.dumps(
                {
                    "error": "reply unavailable; check original state before any resubmission; reconnect if credential rotation reply was lost",
                    "submission_state": "uncertain" if mutation else "not_sent",
                }
            )
        )
        return 3
    except (OSError, ValueError, KeyError):
        print(
            json.dumps(
                {
                    "error": "credential, trust or local state unavailable; check private state permissions and configured portal"
                }
            )
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
