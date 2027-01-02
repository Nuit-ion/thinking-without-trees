"""The input of a job as a list of links, for a machine that is not Kaggle's (docs/IMAGINATION.md, "A machine of our own for two days").

    python kaggle/links.py <plan> <file>          one line a file: where it belongs below /kaggle/input, a tab, the link; a data set is one line, where.zip

Kaggle signs a link for every file of this account that is asked for. Such a link works without an account, for a few hours and for whoever has it. So a rented machine
fetches gigabytes in minutes, nothing has to pass through the computer at home, and no key ever lies on the machine. The list itself is as good as the files: it goes
to that machine and nowhere else, and it is never printed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_school import PLANS  # noqa: E402


def account():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def of_job(api, name: str) -> list:
    """(where it belongs, link, 0) of everything a job has handed over."""
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    owner, slug = name.split("/")
    out, token = [], None
    with api.build_kaggle_client() as kaggle:
        while True:
            ask = ApiListKernelSessionOutputRequest()
            ask.user_name, ask.kernel_slug = owner, slug
            api._set_paging(ask, 100, token)
            got = kaggle.kernels.kernels_api_client.list_kernel_session_output(ask)
            out += [(f"notebooks/{owner}/{slug}/{f.file_name}", f.url, 0) for f in got.files or []]
            token = got.next_page_token
            if not token:
                return out


def of_set(api, name: str) -> list:
    """(where it belongs, link, 1) of a whole data set, as one packed file. One link for every file would be faster to fetch, but so many questions Kaggle refuses to answer."""
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    owner, slug = name.split("/")
    with api.build_kaggle_client() as kaggle:
        ask = ApiDownloadDatasetRequest()
        ask.owner_slug, ask.dataset_slug = owner, slug
        got = kaggle.datasets.dataset_api_client.download_dataset(ask)               # only its head has come so far
        url = got.request.url
        got.close()
    return [(f"datasets/{owner}/{slug}", url, 1)]


def everything(plan: str) -> list:
    p, api = PLANS[plan][2], account()
    return [x for name in p.get("sets", []) for x in of_set(api, name)] + [x for name in p.get("from", []) for x in of_job(api, name)]


def main():
    plan, file = sys.argv[1:]
    rows = everything(plan)
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        for where, url, packed in rows:
            f.write(f"{where}{'.zip' if packed else ''}\t{url}\n")
    count = {}
    for where, *_ in rows:
        name = "/".join(where.split("/")[:3])
        count[name] = count.get(name, 0) + 1
    print(f"{len(rows)} files: " + ", ".join(f"{n} of {name}" for name, n in count.items()))


if __name__ == "__main__":
    main()
