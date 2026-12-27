# Sample photos

Seven images from [MIDV-2020](https://arxiv.org/abs/2107.00396) for trying the app. All documents are mock-ups and the faces are computer-generated.

| File | Source | Expected answer |
|---|---|---|
| `accepted.jpg` | Photo of Albanian ID card 45 | Accepted |
| `glare.jpg` | Photo of Greek passport 64 | Take it again: reflection |
| `cut_off.jpg` | Video frame 295 of Spanish ID card 24 | Take it again: cut off |
| `sideways.jpg` | Photo of Albanian ID card 52, turned by 90 degrees on purpose | Accepted, straightened picture is upright |
| `bank_1_cut_off.jpg` | Video frame 403 of Latvian passport 64 | Take it again: cut off |
| `bank_2_glare.jpg` | Photo of Latvian passport 64 | Take it again: reflection |
| `bank_3_accepted.jpg` | Video frame 313 of Latvian passport 64 | Accepted |

The three `bank_` files show one customer who needs three attempts in the Streamlit demo.

The images were made smaller, to 2,016 pixels on the long side. They stay under [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/). The faces are from [Generated Photos](https://generated.photos/), and the dataset paper is cited in the [main README](../../README.md#license-and-credits).
