# Evaluation protocol

Run python evaluate.py with the supplied defaults. reports/synthetic.json shows expected and predicted categories for nine deterministic fixtures. Their noise-free coordinates follow the estimator family. The test uses a two-pixel tolerance, 0.1 s sampling and quadratic motion. The position metric averages absolute x and y errors at 1, 2, 3 and 5 seconds. ETA error includes matched sampled entries. These are regression cases, not a generalization test. Cases per second excludes video inference.

For authorized real data, provide a constant-frame-rate recording and UTF-8 JSON. Supply one object in frames for each consecutive labeled frame starting at zero. Use the saved road JSON as the optional road field. Coordinates are original-frame left, top, right, bottom. Use stable truth IDs and COCO car, motorcycle, bus or truck labels. ETA is remaining time in seconds to first zone entry. conflict_s is the absolute video time of the labeled conflict. Omit unavailable times. Example schema for a single frame follows.

```json
{"road": {}, "frames": [{"level":"WARNING","conflict_s":3.1,"objects":[{"id":1,"class":"car","box":[20,80,90,125],"eta":3.1},{"id":2,"class":"truck","box":[240,66,330,160],"eta":4.6}]}]}
```

Run python evaluate.py --video clip.mp4 --labels truth.json. The reports/recorded.json file is overwritten on each run. Tracked detections are assigned one-to-one with matching classes and IoU at least 0.5. Unconfirmed boxes without tracker IDs do not count as outputs. ID consistency is the fraction of consecutive matched observations retaining an ID. Forecast error compares against subsequent tracked positions within one sampling interval, not independent truth. ETA error uses matched truth labels. Undefined metrics are null. Warning or critical counts as positive. False alarms count frames. Lead time uses the first true positive for each labeled conflict time. FPS includes decoding, inference and analysis after model construction. Separate held-out roads and dates, include failures, and review every false negative before interpreting results.

## Dataset and license review

- [BDD100K](https://www.bdd100k.com/) offers road scenes and tracking tasks. Moving cameras limit suitability for fixed homographies. The project site returned 503 during review. Verify the data agreement through the provider before acquisition, independently of toolkit licensing.
- [UA-DETRAC](http://detrac-db.rit.albany.edu/) has fixed-camera traffic and occlusion annotations. The old endpoint redirected to a university lab page. Current access and redistribution terms remain unverified. Obtain permission before use.
- [AI City Challenge](https://www.aicitychallenge.org/2024-data-and-evaluation/) lists a dataset request form and track-specific agreements. Review the relevant traffic safety or fisheye track agreement and lens geometry before using footage.
- No third-party dataset is bundled. None of these sources establishes blind-curve conflict ground truth by itself. The optional test uses the upstream Ultralytics bus example as a repeated still.
- The installed Ultralytics package identifies AGPL-3.0. Review [Ultralytics licensing](https://www.ultralytics.com/license) for software and weights, including source obligations for distribution or network use and enterprise alternatives. A copy of the upstream license appears in docs. No license for your own code is selected here. Verify all dependency notices before public release.
