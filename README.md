> [!WARNING]
> **This node is retired and no longer maintained. Do not install it.**
>
> Use the first-party **Lip Sync Video (sync. labs)** node instead:
> - Download: [sync-comfyui-0.1.0.zip](https://assets.sync.so/downloads/comfyui/0.1.0/sync-comfyui-0.1.0.zip) (SHA-256 `2a336957ae2249394464213fa609d9c10d08cf52ccbe12935719c4d50ce15447`)
> - Install, sign-in and migration guide: https://sync.so/docs/plugins-and-extensions/comfy-ui
>
> **Why it was retired:**
> - It evaluated workflow input as code (`eval`), so a crafted workflow could run arbitrary code on your machine. The Comfy Registry banned versions 1.0.8 and 1.0.9 as vulnerable for this reason.
> - It asked you to paste a sync. labs API key into the graph, which ends up in saved and shared workflow files.
>
> The new node signs in through your browser, never stores a key in the workflow, lets you choose which sync. labs organization is billed, and runs `sync-3`.
>
> **To migrate:** quit ComfyUI, delete `custom_nodes/sync-comfyui` (or `custom_nodes/comfyui-sync-lipsync-node`), install the new node from the link above, and open its bundled `workflows/sync-3.json`. Graphs built with this old node don't carry over; rebuild them with the new node.
>
> The original instructions are kept below for reference only.

---

# ComfyUI Sync Lipsync Node

This custom node allows you to perform audio-video lip synchronization inside ComfyUI using a simple interface.

## Installation & Usage

After cloning [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and setting up a virtual environment for it, follow these steps:

1. Navigate to the custom nodes directory:  
   `cd /path/to/ComfyUI/custom_nodes/`

2. Clone this repository:  
   `https://github.com/synchronicity-labs/sync-comfyui.git`

3. Install the required dependencies:  
   `pip install -r requirements.txt`

  **IMPORTANT**: If you want to ignore steps 2-3, just run `comfy node install comfyui-sync-lipsync-node` in your `/path/to/ComfyUI/custom_nodes/`

5. Go back to the main ComfyUI directory and run:  
   `cd /path/to/ComfyUI/`  
   `python main.py`

6. A link will be printed in the terminal — open it in your browser to access the ComfyUI GUI.

7. In the ComfyUI interface:  
   - On the left sidebar, go to the **Nodes** tab.  
   - Search for **Sync**. You will find the sync nodes for video input, audio input, API key, generation process, and output. Connect the first three to the generate node as input and output node as output.
   - Input your video, audio, and API key. For audio and video, you can give a url or a local path as an input. The local files should be in the ComfyUI repository that you are using. If you want to load a video or audio from local, connect the input audio/video nodes to LoadVideo/Audio nodes.  
   - Click **Run** to generate the synced output.
   - It will save the video along with the job_id in a json file. You can also give a desired path and video name in the output node.
    **IMPORTANT**: For more information on each node, hover over them and a description will appear.
---

For issues or contributions, feel free to open a pull request or create an issue in this repository.

