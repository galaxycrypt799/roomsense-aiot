"""RoomSense Classroom. Chạy bằng streamlit run app.py."""
import hashlib
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from onnx_backend import select_heads
from detection_metrics import match_grid
from live_camera import detect_frame, make_live_video_callback
from model_store import MODELS, NAMES, open_model, settings
from occupancy import OccupancyThresholds, classify_room_state, representative_count
from photos import COVER_NAME, draw_boxes, label_boxes, read_photo, samples, school_samples
from school_check import PREDICTIONS
from video import analyze_video, VIDEO_MAX_FRAMES


@st.cache_resource
def load_model(key, sha256):
    # Mã kiểm tra cũng là một phần khóa bộ nhớ đệm.
    return open_model(key)


def show_estimate(count, capacity):
    state = classify_room_state(count, capacity)
    a, b, c = st.columns([1, 1.3, 1.25])
    a.metric("Số người ước tính", count)
    b.metric("Mức sử dụng", f"{100 * count / capacity:.1f}%")
    c.metric("Trạng thái ước tính", state)
    if count == 0:
        st.warning("AI chưa tìm thấy đầu người. Hãy kiểm tra góc chụp trước khi kết luận phòng trống.")
    elif count > capacity:
        st.warning("Số đếm vượt sức chứa đã nhập. Hãy kiểm tra lại số chỗ và những khung bị đếm nhầm.")
    elif abs(count - capacity * 0.75) <= 2 or abs(count - capacity * 0.25) <= 2:
        st.caption("Số đếm gần mốc chuyển trạng thái. Chỉ vài khung thừa hoặc thiếu cũng có thể đổi kết quả.")


def show_photo(raw, label, key, model, threshold, nms, capacity):
    # 1. Khi kéo thanh ngưỡng, Streamlit chạy lại trang. Dùng lại kết quả trong phiên
    # nếu ảnh, mô hình và cách loại khung trùng đều giữ nguyên.
    signature = (hashlib.sha256(raw).hexdigest(), key, nms, settings(key)["sha256"])
    if st.session_state.get("photo_key") != signature:
        frame = read_photo(raw)
        # 2. AI chỉ nhận ảnh và tham số lọc trùng. ms là thời gian xử lý tính bằng mili giây.
        boxes, ms = model.infer(frame, iou=nms)
        st.session_state.photo_result = (frame, boxes, ms)
        st.session_state.photo_key = signature
    frame, boxes, ms = st.session_state.photo_result
    # 3. Mỗi hàng là [x1, y1, x2, y2, điểm]. Cột 4 là điểm vì Python đếm từ 0.
    selected = select_heads(boxes, threshold)
    count = len(selected)
    # 4. Sức chứa chỉ dùng từ đây, nên đổi số chỗ sẽ giữ nguyên số khung.
    show_estimate(count, capacity)
    # 5. Nhãn là đáp án để chấm khi đã có dự đoán. Ảnh tự tải lên vẫn đếm được khi thiếu nhãn.
    ground = label_boxes(label, frame.shape) if label else None
    if ground is not None:
        hits = int(match_grid(selected, ground)[:, 0].sum())
        diff = count - len(ground)
        message = "Khớp tổng số" if not diff else f"Đếm {'thừa' if diff > 0 else 'thiếu'} {abs(diff)} người"
        st.info(f"{message}. Ảnh có {len(ground)} nhãn. AI khớp {hits} vị trí, có {count-hits} khung thừa và bỏ sót {len(ground)-hits} nhãn.")
    left, right = st.columns(2)
    show_truth = ground is not None and left.checkbox("Hiện nhãn gốc", value=True)
    numbered = (right if ground is not None else left).checkbox("Đánh số các khung AI", value=True)
    left, right = st.columns(2)
    if show_truth:
        left.image(draw_boxes(frame, ground, False, (126, 255, 57)), channels="BGR",
                   caption="SCUT-HEAD A, tập hiệu chỉnh. Khung xanh là nhãn gốc.", width="stretch")
    else:
        left.image(frame, channels="BGR", caption="Ảnh đầu vào", width="stretch")
    marked = draw_boxes(frame, selected, numbered)
    right.image(marked, channels="BGR", caption=f"Khung vàng do {NAMES[key]} tìm thấy", width="stretch")
    mean = f"{selected[:, 4].mean():.3f}" if count else "không có khung"
    st.caption(f"Ngưỡng {threshold:.2f}. Điểm trung bình {mean}. Xử lý {ms:.0f} ms (tương đương {1000/max(ms, 0.01):.1f} ảnh/giây, chưa tính hiển thị). "
               "Điểm của khung không cho biết xác suất đếm đúng cả ảnh.")
    if ground is None:
        reviews = st.session_state.setdefault("reviewed_counts", {})
        manual = st.number_input("Bạn đếm được bao nhiêu người? (có thể bỏ qua)", 0, 5000,
                                 value=reviews.get(signature[0]), key="manual_" + signature[0])
        if manual is None:
            reviews.pop(signature[0], None)
        else:
            reviews[signature[0]] = manual
            st.write(f"Chênh lệch so với bạn đếm tay là {abs(count - manual)} người.")
    data = pd.DataFrame(selected, columns=["x1", "y1", "x2", "y2", "diem"])
    data.insert(0, "stt", np.arange(1, count + 1))
    data["mo_hinh"], data["nguong"] = key, threshold
    with st.expander("Vì sao số đếm thay đổi khi kéo ngưỡng?"):
        st.write("Mỗi khung ứng viên có một điểm. Tăng ngưỡng sẽ bỏ các khung điểm thấp. "
                 "Điều này có thể loại khung nhầm và cũng có thể bỏ sót người ngồi xa.")
        if ground is not None:
            st.write("Một khung khớp nếu phần giao chiếm ít nhất 50% phần hợp với một nhãn chưa ghép. Mỗi nhãn chỉ khớp một lần.")
        st.dataframe(data.round(3), hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.download_button("Tải ảnh đã khoanh", cv2.imencode(".jpg", marked)[1].tobytes(),
                      "roomsense.jpg", "image/jpeg", on_click="ignore")
    b.download_button("Tải CSV từng khung", data.to_csv(index=False).encode("utf-8-sig"),
                      "vi_tri_dau.csv", "text/csv", on_click="ignore")


def image_page(key, model, threshold, nms, capacity):
    school = school_samples()
    options = (["Ảnh trường mình"] if school else []) + ["Ảnh mẫu", "Tải ảnh", "Chụp bằng camera"]
    source = st.radio("Nguồn ảnh", options, horizontal=True)
    label = None
    if source == "Ảnh trường mình":
        choices = {f"Ảnh {i:02d} · {path.name}": path for i, path in enumerate(school.values(), 1)}
        default = next((i for i, p in enumerate(choices.values()) if p.name == COVER_NAME), 0)
        path = choices[st.selectbox(f"Chọn một trong {len(choices)} ảnh lớp học", list(choices), index=default)]
        raw = path.read_bytes()
        st.caption("Nhóm tự sưu tầm. Bạn có thể nhập số đếm tay dưới ảnh để đối chiếu. Mỗi tệp trùng chỉ hiện một lần.")
    elif source == "Ảnh mẫu":
        choices = samples()
        if not choices:
            st.info("Chọn Tải ảnh để dùng ảnh của bạn.")
            return
        name = st.selectbox("Chọn ảnh để thử", list(choices))
        path, label = choices[name]
        raw = path.read_bytes()
        if not label:
            st.caption("Ảnh minh họa từ Wikimedia Commons, chưa có số người đối chiếu.")
    else:
        if source == "Tải ảnh":
            image = st.file_uploader("Chọn ảnh lớp học, tối đa 20 MB", type=["jpg", "jpeg", "png", "webp"])
        else:
            st.caption("Bật quyền camera cho trang web. Trên điện thoại cần HTTPS.")
            image = st.camera_input("Chụp ảnh lớp học")
        if image is None:
            st.session_state.pop("photo_result", None)
            st.session_state.pop("photo_key", None)
            return
        raw = image.getvalue()
    try:
        show_photo(raw, label, key, model, threshold, nms, capacity)
        if source == "Ảnh trường mình" and PREDICTIONS.exists():
            with st.expander("So sánh các mô hình trên ảnh trường mình"):
                review_school(school)
    except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError):
        logging.exception("Ảnh không hợp lệ")
        st.error("Không đọc được ảnh. Hãy chọn ảnh JPG hoặc PNG dưới 20 MB và tối đa 25 triệu điểm ảnh.")


def review_school(school):
    st.caption("Bảng dùng kết quả đã chạy ở ngưỡng mặc định. Kéo thanh ngưỡng chỉ thay đổi ảnh phía trên. "
               "Số đếm tay chỉ lưu trong phiên này. Hãy tải CSV trước khi đóng.")
    data = pd.read_csv(PREDICTIONS)
    table = pd.DataFrame({"Ảnh": [f"{i:02d}" for i in range(1, len(school)+1)]}, index=list(school))
    table["Đếm tay"] = table.index.map(st.session_state.get("reviewed_counts", {}))
    for key in NAMES:
        spec = settings(key)
        rows = data[(data.model == key) & (data.model_sha256 == spec["sha256"]) &
                    (data.threshold == spec["threshold"])]
        if len(rows):
            table[f"{NAMES[key]} ({spec['threshold']:.2f})"] = rows.set_index("sha256").pred
    table = table.astype({col: "Int64" for col in table.columns[1:]})
    st.dataframe(table, hide_index=True, width="stretch")
    compared = table.dropna()
    if not compared.empty and len(table.columns) > 2:
        st.write(f"Sai số trung bình trên {len(compared)} ảnh đã đối chiếu, tính theo người mỗi ảnh")
        for column in table.columns[2:]:
            st.write(f"{column} · {(compared[column]-compared['Đếm tay']).abs().mean():.2f}")
    else:
        st.caption("Chưa có đủ dữ liệu đối chiếu để tính sai số.")
    table["Tệp"] = [p.name for p in school.values()]
    st.download_button("Tải bảng đối chiếu", table.to_csv(index=False).encode("utf-8-sig"),
                       "doi_chieu.csv", "text/csv", on_click="ignore")


def video_page(key, model, threshold, nms, capacity):
    rtsp = os.getenv("ROOMSENSE_RTSP_URL", "")
    options = ["Tải video", "Camera trực tiếp"]
    if rtsp.startswith(("rtsp://", "rtsps://")):
        options.append("Camera IP")
    source = st.radio("Nguồn video", options, horizontal=True)
    args = model, threshold, nms, capacity, OccupancyThresholds()
    if source == "Camera trực tiếp":
        from streamlit_webrtc import webrtc_streamer
        st.caption("Bấm START và cho phép camera. Video gửi tới máy chủ để đếm. Bấm STOP khi xong. "
                   "Nếu mạng chặn WebRTC, hãy dùng tab Ảnh để chụp một khung.")
        webrtc_streamer(key=f"live_{key}_{threshold}_{capacity}",
                        video_frame_callback=make_live_video_callback(*args),
                        rtc_configuration={"iceServers": []},
                        media_stream_constraints={"video": {"width": {"ideal": 640},
                                                          "frameRate": {"ideal": 10}}, "audio": False})
        return
    if source == "Camera IP":
        if st.button("Lấy một ảnh từ camera IP"):
            cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                       cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            try:
                ok, frame = cap.read()
                if not ok:
                    st.error("Không nhận được ảnh. Kiểm tra kết nối camera IP trên máy chạy ứng dụng.")
                    return
                count, _, ms, marked = detect_frame(model, frame, threshold, nms)
                show_estimate(count, capacity)
                st.image(marked, caption=f"Xử lý {ms:.0f} ms")
            finally:
                cap.release()
        return
    st.caption("Cứ 15 khung hình, ứng dụng lấy 1 khung. Tối đa 120 mẫu đầu. Kết quả tóm tắt là trung vị làm tròn.")
    upload = st.file_uploader("Video lớp học, tối đa 200 MB", type=["mp4", "mov", "avi", "mkv"])
    if not upload:
        st.session_state.pop("video_result", None)
        return
    identity = (upload.file_id, key, settings(key)["sha256"], threshold, nms)
    if st.button("Phân tích video", type="primary"):
        st.session_state.pop("video_result", None)
        try:
            with st.spinner("Đang đếm từng khung hình…"):
                table, last = analyze_video(upload.getvalue(), upload.name, *args)
            st.session_state.video_result = identity, table, last
        except (OSError, ValueError, RuntimeError, cv2.error):
            st.error("Không xử lý được video. Hãy thử tệp MP4 có tốc độ khung hình hợp lệ.")
            return
    saved = st.session_state.get("video_result")
    if saved and saved[0] == identity:
        table = saved[1].copy()
        column = "so_nguoi_uoc_luong"
        table["trang_thai_phong"] = [classify_room_state(int(n), capacity) for n in table[column]]
        table["mo_hinh"], table["nguong"], table["suc_chua"] = key, threshold, capacity
        show_estimate(representative_count(table[column].tolist()), capacity)
        st.write(f"{len(table)} mẫu đến giây {table.thoi_diem_giay.iloc[-1]:.2f}. "
                 f"Khung cuối có {table[column].iloc[-1]} người. Mỗi khung được đếm riêng.")
        if len(table) == VIDEO_MAX_FRAMES:
            st.caption("Đã đạt giới hạn lấy mẫu. Phần còn lại của video, nếu có, chưa được phân tích.")
        a, b = st.columns(2)
        a.image(saved[2], caption="Khung cuối trong các mẫu", width="stretch")
        b.line_chart(table.set_index("thoi_diem_giay")[column], x_label="Giây", y_label="Số người")
        st.download_button("Tải CSV video", table.to_csv(index=False).encode("utf-8-sig"),
                           "video.csv", "text/csv", on_click="ignore")
    elif saved:
        st.info("Đầu vào hoặc cấu hình đã đổi. Bấm Phân tích video để tính lại.")


def main():
    st.set_page_config(page_title="RoomSense AI", layout="wide")
    st.markdown("<style>.stMainBlockContainer{padding-top:3.7rem}section[data-testid=stSidebar] .stMetric{min-width:0}</style>", unsafe_allow_html=True)
    st.title("Đếm người trong lớp học")
    st.write("Chọn ảnh, video hoặc camera trực tiếp. Mỗi khung vàng đánh dấu một vùng AI cho là đầu người. Bạn có thể đếm lại để kiểm tra.")
    with st.sidebar:
        st.header("RoomSense AI")
        capacity = int(st.number_input("Sức chứa phòng (người)", 1, 1000, 40))
        available = [k for k in NAMES if (MODELS / f"{k}.onnx").is_file()]
        if not available:
            st.error("Thiếu mô hình ONNX trong roomsense-aiot/models.")
            st.stop()
        key = st.selectbox("Mô hình", available, format_func=NAMES.get)
        try:
            spec = settings(key)
            default = spec["threshold"]
            if not (0.05 <= default <= 0.95 and 0 < spec["nms_iou"] <= 1
                    and isinstance(spec["sha256"], str) and len(spec["sha256"]) == 64):
                raise ValueError("Cấu hình không hợp lệ")
        except (OSError, ValueError, KeyError, TypeError):
            st.error("Không đọc được cấu hình mô hình. Hãy kiểm tra tệp JSON trong roomsense-aiot/models.")
            st.stop()
        threshold = st.slider("Ngưỡng giữ khung", 0.05, 0.95, default, 0.05, key=f"threshold_{key}")
        st.caption(f"Nhóm chọn {default:.2f} trên 400 ảnh lớp học. Tăng ngưỡng có thể loại khung nhầm, nhưng cũng dễ bỏ sót người ở xa.")
        with st.expander("Cách đọc trạng thái"):
            st.write("0 người là trống. Đến 25% là ít người. Từ 75% là đông/đầy. Khoảng giữa là đang sử dụng.")
            st.write("Thay sức chứa chỉ làm đổi tỷ lệ và trạng thái. AI chỉ đếm người nhìn thấy.")
        st.caption("Chỉ dùng hình ảnh được phép. Máy chủ xử lý ảnh, không điểm danh. Video tải lên dùng tệp tạm.")
    with st.spinner("Đang mở mô hình…"):
        try:
            model = load_model(key, spec["sha256"])
        except Exception:
            logging.exception("Không mở được mô hình")
            st.error("Không mở được mô hình đã chọn. Kiểm tra tệp ONNX và mã SHA-256 hoặc chọn mô hình khác.")
            st.stop()
    image_tab, video_tab = st.tabs(["Ảnh", "Video"], on_change="rerun")
    args = key, model, threshold, spec["nms_iou"], capacity
    if image_tab.open:
        with image_tab:
            image_page(*args)
    if video_tab.open:
        with video_tab:
            video_page(*args)


if __name__ == "__main__":
    # Khi chạy bằng Streamlit, theo nhánh Ảnh từ main → image_page → show_photo.
    main()
