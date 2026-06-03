# CSV-JSON 샘플 매칭 점검

- 검사 대상: `D:\크로스핏_동작_데이터\02_라벨링데이터\Training`
- 샘플 수: 10개
- CSV-JSON 매칭 PASS: 10/10개
- 제안서 기준 피처 수 PASS: 0/10개

## 검사 기준

- `3d_points.csv` 컬럼 수가 `image_filename + 108개 좌표 피처`인지 확인
- 세트 폴더 아래 `camera0~camera7/video/annotation.json` 8개가 있는지 확인
- JSON의 `motion_category2/3/4`가 폴더명과 일치하는지 확인
- JSON의 `start_frame/end_frame`이 CSV 프레임 범위 안에 있는지 확인
- 8개 카메라의 annotation 라벨과 프레임 구간이 동일한지 확인
- 제안서 기준인 `36관절 × 3좌표 = 108피처`와 실제 CSV 피처 수를 비교

## 결과 요약

|No|동작|오류유형|Actor|Set|CSV rows|피처|관절|JSON label|Frame range|Cameras|Pair|Schema|
|---:|---|---|---|---:|---:|---:|---:|---|---|---:|---|---|
|1|데드리프트|가슴및고관절오류|CA01|1|359|78|26|데드리프트/가슴및고관절오류|116-284|8|PASS|CHECK: actual 78 features (26 joints)|
|2|스모데드리프트하이풀|어깨오류|CA01|2|261|78|26|스모데드리프트하이풀/어깨오류|76-214|8|PASS|CHECK: actual 78 features (26 joints)|
|3|에어스쿼트|고관절오류|CA01|1|152|78|26|에어스쿼트/고관절오류|30-133|8|PASS|CHECK: actual 78 features (26 joints)|
|4|오버헤드스쿼트|오버헤드팔중심오류|CA01|3|454|78|26|오버헤드스쿼트/오버헤드팔중심오류|188-302|8|PASS|CHECK: actual 78 features (26 joints)|
|5|프런트스쿼트|정상|CA01|1|567|78|26|프런트스쿼트/정상|275-400|8|PASS|CHECK: actual 78 features (26 joints)|
|6|메디신볼클린|고관절신전부재오류|CA01|1|344|78|26|메디신볼클린/고관절신전부재오류|126-217|8|PASS|CHECK: actual 78 features (26 joints)|
|7|숄더프레스|오버헤드팔중심오류|CA01|1|461|78|26|숄더프레스/오버헤드팔중심오류|193-263|8|PASS|CHECK: actual 78 features (26 joints)|
|8|저크프레스|고관절및무릎신전부재오류|CA01|1|493|78|26|저크프레스/고관절및무릎신전부재오류|198-239|8|PASS|CHECK: actual 78 features (26 joints)|
|9|푸쉬프레스|가슴기울임오류|CA01|1|537|78|26|푸쉬프레스/가슴기울임오류|244-345|8|PASS|CHECK: actual 78 features (26 joints)|
|10|데드리프트|고관절이동오류|CA01|1|262|78|26|데드리프트/고관절이동오류|75-210|8|PASS|CHECK: actual 78 features (26 joints)|

## 해석

- 샘플 10개 모두 CSV의 프레임 범위 안에 JSON annotation 구간이 존재함.
- JSON 라벨의 운동명과 오류유형이 세트 폴더 경로와 일치함.
- 각 세트마다 8개 카메라의 annotation이 존재하며, 라벨과 프레임 구간이 동일함.
- 따라서 3D CSV와 JSON 라벨은 세트 폴더 기준으로 정상 매칭 가능함.
- 단, 실제 CSV는 `image_filename + 78개 좌표 피처` 구조이며, 이는 `26관절 × 3좌표`에 해당함.
- 제안서에 적힌 `36관절 × 3좌표 = 108피처`와 실제 파일 스키마가 다르므로 전처리 코드와 발표 설명에서 수정 필요함.