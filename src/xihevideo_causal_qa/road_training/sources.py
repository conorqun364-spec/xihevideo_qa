"""Official acquisition references, checked 2026-11-19; no automatic downloads."""

SOURCES = [
    {
        'id': 'mio-tcd-localization',
        'implemented': True,
        'page': 'https://tcd.miovision.com/challenge/dataset.html',
        'images_url': 'https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar',
        'annotations_url': 'https://tcd.miovision.com/static/dataset/MIO-TCD-Localization-Code.tar',
        'images_total': 137743,
        'images_labelled_train': 110000,
        'images_blind_test': 27743,
        'images_archive_bytes': 3739303424,
        'access': 'Official direct download verified by HTTP HEAD 200. No bulk download performed.',
        'license_note': 'Official page limits use to non-commercial purposes; verify permission before commercial use.',
        'format': 'gt_train.csv: headerless image_id,class,x1,y1,x2,y2; inclusive pixel endpoints.',
        'split_note': 'Official blind test has no supplied ground truth. Build internal splits from labelled train only.',
    },
    {
        'id': 'bdd100k',
        'implemented': False,
        'page': 'https://doc.bdd100k.com/download.html',
        'access': 'Use official portal: 100K Images and Detection 2020 Labels; access conditions may change.',
        'license_note': 'Review the official license and commercial-use conditions before use.',
        'scope_note': 'Driving viewpoint; supplemental candidate, no converter in this release.',
    },
    {
        'id': 'visdrone',
        'implemented': False,
        'page': 'https://github.com/VisDrone/VisDrone-Dataset',
        'access': 'Official repository lists detection dataset download locations.',
        'license_note': 'Review dataset research-use conditions before use.',
        'scope_note': 'Drone viewpoint; supplemental candidate, no converter in this release.',
    },
]
