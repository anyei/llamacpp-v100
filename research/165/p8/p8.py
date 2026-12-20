import base64, json, sys, urllib.request, glob
port, out = sys.argv[1], sys.argv[2]
def chat(body): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
imgs = sorted(glob.glob("*.png") + glob.glob("*.jpeg")); res = []
for im in imgs:
    mime = "image/png" if im.endswith("png") else "image/jpeg"
    url = "data:%s;base64,%s" % (mime, base64.b64encode(open(im, "rb").read()).decode())
    for q in ["Describe this image in two sentences.", "Transcribe the largest text in this image, then list its main colors."]:
        r = chat({"messages": [{"role": "user", "content": [{"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": url}}]}], "temperature": 0, "max_tokens": 120, "logprobs": True, "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}})
        c = r["choices"][0]; lp = [(t["token"], round(t["logprob"], 4)) for t in c["logprobs"]["content"]]
        res.append({"img": im, "q": q, "text": c["message"]["content"], "lp": lp, "n_prompt": r["usage"]["prompt_tokens"]})
        print("[%s] %s (%d prompt tokens)\n   %s" % (im, q, r["usage"]["prompt_tokens"], c["message"]["content"].replace("\n", " ")[:420]), flush=True)
json.dump(res, open(out, "w"))
