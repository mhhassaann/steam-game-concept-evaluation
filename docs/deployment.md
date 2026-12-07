# Deploying the app to Streamlit Community Cloud

The app is deployed straight from this GitHub repository. (Hugging Face was the first plan, but its Docker option needed payment.)

**Live app:** https://steam-game-concept-evaluation.streamlit.app/

## Steps

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository.
2. Click **Create app**, then choose that you already have an app.
3. Fill in:
   - Repository: `mhhassaann/steam-game-concept-evaluation`
   - Branch: `main`
   - Main file path: `app/app.py`
4. Under **Advanced settings**, choose Python **3.12**.
5. Click **Deploy** and wait for the app to start.

Dependencies are read from `app/requirements.txt`, which sits next to the entry file and takes priority over the one in the repository root.

## Check

On the **Evaluate** page press **Use example text**, then enter genres *Indie, RPG*; tags *Pixel Graphics, Story Rich, 2D, Exploration, Puzzle*; feature *Single-player*; price 14.99; 30 achievements; 6 supported languages; 0 voiced languages; Windows and Mac. The score should be **87%**.

## Updating

Pushing a new commit to `main` updates the app.

## Notes

- Keep `scikit-learn==1.6.1`: the saved model was created with that version.
- If it fails, read the log panel on the right of the app page.
- `app/Dockerfile` is kept for hosting on a Docker platform later; Community Cloud does not use it.
