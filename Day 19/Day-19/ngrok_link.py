"""Read a running ngrok agent's local API and add its day-19 link to README.md."""

import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen


def main():
    try:
        with urlopen("http://127.0.0.1:4040/api/tunnels", timeout=4) as response:
            tunnels = json.load(response)["tunnels"]
    except (OSError, KeyError, ValueError) as e:
        raise SystemExit(
            "Start ngrok on port 8519 and check its local interface on port 4040."
        ) from e
    for tunnel in tunnels:
        address = urlparse(tunnel["config"]["addr"])
        url = tunnel["public_url"]
        parsed = urlparse(url)
        if (
            address.hostname in ("127.0.0.1", "localhost")
            and address.port == 8519
            and parsed.scheme == "https"
            and parsed.hostname
            and parsed.netloc == parsed.hostname
            and parsed.path in ("", "/")
            and not parsed.query
            and not parsed.fragment
        ):
            path = Path(__file__).resolve().with_name("README.md")
            lines = path.read_text(encoding="utf8").splitlines()
            for i, line in enumerate(lines):
                if line.startswith("**Public demo**"):
                    lines[i] = (
                        f"**Public demo** [Open the Streamlit app]({url}) (available while the tunnel runs)"
                    )
                    path.write_text("\n".join(lines) + "\n", encoding="utf8")
                    print("README updated. Verify the live app at", url)
                    return
            raise SystemExit("README demo line missing.")
    raise SystemExit("No HTTPS tunnel targeting local port 8519 was found.")


if __name__ == "__main__":
    main()
