import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


def normalize_key(text: str) -> str:
    """Chuẩn hóa khóa so khớp (bỏ phân biệt hoa/thường, khoảng trắng và dấu gạch dưới)."""
    return re.sub(r"[\s_]+", "", str(text).strip().lower())


# 1. Từ điển chuẩn y khoa cho toàn bộ 131 triệu chứng
RAW_SYMPTOMS_VI = {
    "itching": "Ngứa da",
    "skin_rash": "Phát ban trên da",
    "nodal_skin_eruptions": "Nổi nốt sần dưới da",
    "continuous_sneezing": "Hắt hơi liên tục",
    "shivering": "Run rẩy, ớn lạnh",
    "chills": "Rét run",
    "joint_pain": "Đau khớp",
    "stomach_pain": "Đau dạ dày (vùng thượng vị)",
    "acidity": "Ợ chua, tăng axit dạ dày",
    "ulcers_on_tongue": "Loét lưỡi",
    "muscle_wasting": "Teo cơ",
    "vomiting": "Nôn mửa",
    "burning_micturition": "Tiểu buốt, nóng rát khi đi tiểu",
    "spotting_urination": "Tiểu ra đốm máu",
    "fatigue": "Mệt mỏi kéo dài",
    "weight_gain": "Tăng cân bất thường",
    "anxiety": "Lo âu, bồn chồn",
    "cold_hands_and_feets": "Lạnh tay chân",
    "cold_hands_and_feet": "Lạnh tay chân",
    "mood_swings": "Thay đổi tâm trạng thất thường",
    "weight_loss": "Sụt cân bất thường",
    "restlessness": "Bứt rứt, đứng ngồi không yên",
    "lethargy": "Lờ đờ, uể oải",
    "patches_in_throat": "Mảng trắng hoặc vết loét trong họng",
    "irregular_sugar_level": "Đường huyết dao động bất thường",
    "cough": "Ho",
    "high_fever": "Sốt cao",
    "sunken_eyes": "Mắt trũng sâu",
    "breathlessness": "Khó thở, hụt hơi",
    "sweating": "Đổ mồ hôi nhiều",
    "dehydration": "Mất nước",
    "indigestion": "Khó tiêu, đầy bụng",
    "headache": "Đau đầu",
    "yellowish_skin": "Vàng da",
    "dark_urine": "Nước tiểu sẫm màu",
    "nausea": "Buồn nôn",
    "loss_of_appetite": "Chán ăn, mất cảm giác ngon miệng",
    "pain_behind_the_eyes": "Đau sau hốc mắt",
    "back_pain": "Đau lưng",
    "constipation": "Táo bón",
    "abdominal_pain": "Đau bụng",
    "diarrhoea": "Tiêu chảy",
    "diarrhea": "Tiêu chảy",
    "mild_fever": "Sốt nhẹ",
    "yellow_urine": "Nước tiểu màu vàng đậm",
    "yellowing_of_eyes": "Vàng mắt (vàng củng mạc)",
    "acute_liver_failure": "Suy gan cấp",
    "fluid_overload": "Ứ dịch trong cơ thể",
    "swelling_of_stomach": "Chướng bụng, sưng vùng bụng",
    "swelled_lymph_nodes": "Sưng hạch bạch huyết",
    "malaise": "Khó chịu toàn thân, mệt rã rời",
    "blurred_and_distorted_vision": "Nhìn mờ, méo hình",
    "phlegm": "Đờm trong cổ họng",
    "throat_irritation": "Ngứa rát cổ họng",
    "redness_of_eyes": "Đỏ mắt",
    "sinus_pressure": "Nặng vùng xoang, tức mặt",
    "runny_nose": "Sổ mũi",
    "congestion": "Nghẹt mũi",
    "chest_pain": "Đau tức ngực",
    "weakness_in_limbs": "Yếu tay chân",
    "fast_heart_rate": "Nhịp tim nhanh",
    "pain_during_bowel_movements": "Đau khi đi đại tiện",
    "pain_in_anal_region": "Đau vùng hậu môn",
    "bloody_stool": "Đi ngoài ra máu",
    "irritation_in_anus": "Ngứa rát vùng hậu môn",
    "neck_pain": "Đau cổ",
    "dizziness": "Chóng mặt",
    "cramps": "Chuột rút",
    "bruising": "Dễ bầm tím trên da",
    "obesity": "Béo phì",
    "swollen_legs": "Phù chân, sưng cẳng chân",
    "swollen_blood_vessels": "Sưng giãn mạch máu (tĩnh mạch)",
    "puffy_face_and_eyes": "Sưng húp mặt và mắt",
    "enlarged_thyroid": "Tuyến giáp to (bướu cổ)",
    "brittle_nails": "Móng tay giòn, dễ gãy",
    "swollen_extremeties": "Sưng phù các chi",
    "swollen_extremities": "Sưng phù các chi",
    "excessive_hunger": "Đói cồn cào bất thường",
    "extra_marital_contacts": "Quan hệ tình dục không an toàn",
    "drying_and_tingling_lips": "Môi khô và tê ngứa",
    "slurred_speech": "Nói ngọng, nói khó",
    "knee_pain": "Đau đầu gối",
    "hip_joint_pain": "Đau khớp háng",
    "muscle_weakness": "Yếu cơ",
    "stiff_neck": "Cứng cổ",
    "swelling_joints": "Sưng khớp",
    "movement_stiffness": "Cứng khớp khi vận động",
    "spinning_movements": "Cảm giác quay cuồng (chóng mặt tiền đình)",
    "loss_of_balance": "Mất thăng bằng",
    "unsteadiness": "Đi đứng loạng choạng, không vững",
    "weakness_of_one_body_side": "Yếu liệt một bên cơ thể",
    "loss_of_smell": "Mất khứu giác",
    "bladder_discomfort": "Khó chịu vùng bàng quang",
    "foul_smell_of_urine": "Nước tiểu có mùi hôi nặng",
    "continuous_feel_of_urine": "Buồn tiểu liên tục",
    "passage_of_gases": "Đầy hơi, xì hơi nhiều",
    "internal_itching": "Ngứa râm ran bên trong cơ thể",
    "toxic_look_(typhos)": "Vẻ mặt nhiễm độc, lơ mơ (kiểu thương hàn)",
    "depression": "Trầm cảm, buồn bã kéo dài",
    "irritability": "Dễ cáu gắt, kích thích",
    "muscle_pain": "Đau nhức cơ bắp",
    "altered_sensorium": "Rối loạn tri giác, lú lẫn",
    "red_spots_over_body": "Nổi đốm đỏ khắp cơ thể",
    "belly_pain": "Đau bụng vùng quanh rốn / bụng dưới",
    "abnormal_menstruation": "Rối loạn kinh nguyệt",
    "dischromic_patches": "Mảng da đổi màu (mất sắc tố)",
    "watering_from_eyes": "Chảy nước mắt nhiều",
    "increased_appetite": "Thèm ăn tăng bất thường",
    "polyuria": "Tiểu nhiều lần, lượng nước tiểu lớn",
    "family_history": "Tiền sử gia đình có người mắc bệnh",
    "mucoid_sputum": "Đờm nhầy đặc",
    "rusty_sputum": "Đờm màu gỉ sắt",
    "lack_of_concentration": "Khó tập trung",
    "visual_disturbances": "Rối loạn thị giác",
    "receiving_blood_transfusion": "Tiền sử truyền máu",
    "receiving_unsterile_injections": "Tiền sử tiêm chích không vô trùng",
    "coma": "Hôn mê",
    "stomach_bleeding": "Xuất huyết dạ dày",
    "distention_of_abdomen": "Bụng trướng căng",
    "history_of_alcohol_consumption": "Tiền sử sử dụng rượu bia",
    "blood_in_sputum": "Ho ra máu / đờm lẫn máu",
    "prominent_veins_on_calf": "Nổi rõ tĩnh mạch ở bắp chân",
    "palpitations": "Đánh trống ngực, hồi hộp",
    "painful_walking": "Đau khi đi lại",
    "pus_filled_pimples": "Mụn mủ trên da",
    "blackheads": "Mụn đầu đen",
    "scurring": "Sẹo lõm / sẹo mụn trên da",
    "scarring": "Sẹo lõm / sẹo mụn trên da",
    "skin_peeling": "Bong tróc da",
    "silver_like_dusting": "Vảy da màu trắng bạc",
    "small_dents_in_nails": "Vết lõm nhỏ trên móng tay",
    "inflammatory_nails": "Viêm quanh móng tay",
    "blister": "Mụn nước, phồng rộp da",
    "red_sore_around_nose": "Vết loét đỏ quanh mũi",
    "yellow_crust_ooze": "Vảy màu vàng rỉ dịch",
}

# 2. Từ điển chuẩn y khoa cho toàn bộ 41 bệnh (tên, mô tả & 4 biện pháp phòng ngừa)
RAW_DISEASES_INFO_VI = {
    "(vertigo) Paroymsal  Positional Vertigo": {
        "name_vi": "Chóng mặt tư thế kịch phát lành tính (BPPV)",
        "description": "Rối loạn tiền đình tai trong gây ra các cơn chóng mặt quay cuồng ngắn mỗi khi thay đổi tư thế đầu đột ngột.",
        "precautions": [
            "Nằm nghỉ yên tĩnh ở nơi thoáng mát khi cơn chóng mặt xuất hiện",
            "Tránh xoay đầu hoặc đứng dậy quá đột ngột",
            "Hạn chế thay đổi tư thế nhanh, ngồi chậm rãi trước khi bước xuống giường",
            "Thăm khám chuyên khoa Tai Mũi Họng hoặc Thần kinh để tập phục hồi tiền đình",
        ],
    },
    "AIDS": {
        "name_vi": "Hội chứng suy giảm miễn dịch mắc phải (AIDS)",
        "description": "Giai đoạn muộn của nhiễm virus HIV làm suy yếu nghiêm trọng hệ miễn dịch, khiến cơ thể dễ mắc các nhiễm trùng cơ hội.",
        "precautions": [
            "Tránh tiếp xúc trực tiếp với máu hoặc dịch tiết qua vết thương hở",
            "Không dùng chung kim tiêm, dao cạo hoặc vật dụng sắc nhọn",
            "Khám chuyên khoa truyền nhiễm để xét nghiệm và điều trị ARV kịp thời",
            "Tuân thủ chặt chẽ phác đồ điều trị và lịch tái khám định kỳ",
        ],
    },
    "Acne": {
        "name_vi": "Mụn trứng cá",
        "description": "Tình trạng viêm nang lông tuyến bã do bít tắc dầu thừa và tế bào chết, biểu hiện bằng mụn đầu đen, mụn mủ và sẹo da.",
        "precautions": [
            "Rửa mặt sạch nhẹ nhàng 2 lần mỗi ngày bằng sản phẩm phù hợp",
            "Tránh ăn nhiều đồ dầu mỡ, cay nóng và đường tinh luyện",
            "Uống đủ nước mỗi ngày để hỗ trợ cân bằng độ ẩm da",
            "Tránh lạm dụng nhiều loại mỹ phẩm hoặc tự ý nặn mụn",
        ],
    },
    "Alcoholic hepatitis": {
        "name_vi": "Viêm gan do rượu",
        "description": "Tình trạng viêm và tổn thương tế bào gan xảy ra do tiêu thụ rượu bia quá mức trong thời gian dài, có thể dẫn đến xơ gan.",
        "precautions": [
            "Ngừng sử dụng hoàn toàn rượu bia và đồ uống có cồn",
            "Đi khám chuyên khoa Gan mật để đánh giá chức năng gan",
            "Sử dụng thuốc đúng theo chỉ định của bác sĩ, không tự ý dùng thuốc hại gan",
            "Theo dõi sát sức khỏe và tái khám đúng lịch hẹn",
        ],
    },
    "Allergy": {
        "name_vi": "Dị ứng",
        "description": "Phản ứng quá mẫn của hệ miễn dịch trước các tác nhân bên ngoài như phấn hoa, bụi mịn, thực phẩm hoặc thay đổi thời tiết.",
        "precautions": [
            "Chườm mát vùng da ngứa hoặc kích ứng nếu cần thiết",
            "Đeo khẩu trang, che mũi miệng khi tiếp xúc môi trường bụi hoặc phấn hoa",
            "Sử dụng thuốc kháng dị ứng theo hướng dẫn của bác sĩ hoặc dược sĩ",
            "Theo dõi và ghi nhận tác nhân gây dị ứng để tránh tái tiếp xúc",
        ],
    },
    "Arthritis": {
        "name_vi": "Viêm khớp",
        "description": "Tình trạng sưng đau, cứng khớp và hạn chế vận động tại một hoặc nhiều khớp do viêm hoặc thoái hóa mô khớp.",
        "precautions": [
            "Duy trì các bài tập vận động nhẹ nhàng phù hợp với khớp",
            "Áp dụng liệu pháp nóng hoặc lạnh để giảm đau cứng khớp",
            "Tham khảo vật lý trị liệu chuyên biệt theo hướng dẫn chuyên môn",
            "Xoa bóp nhẹ nhàng và đi khám chuyên khoa Cơ Xương Khớp",
        ],
    },
    "Bronchial Asthma": {
        "name_vi": "Hen phế quản",
        "description": "Bệnh viêm mạn tính đường dẫn khí gây co thắt phế quản từng cơn với các dấu hiệu ho, khò khè, nặng ngực và khó thở.",
        "precautions": [
            "Đeo khẩu trang, tránh khói bụi, khói thuốc lá và dị nguyên đường thở",
            "Giữ bình tĩnh và tập hít thở sâu, chậm khi có dấu hiệu khó thở",
            "Nhờ hỗ trợ y tế ngay lập tức nếu cơn khó thở tăng nặng",
            "Tránh xa các tác nhân dễ kích phát cơn hen và mang theo thuốc dự phòng",
        ],
    },
    "Cervical spondylosis": {
        "name_vi": "Thoái hóa đốt sống cổ",
        "description": "Sự bào mòn tự nhiên của đĩa đệm và đốt sống vùng cổ gây đau mỏi cổ gáy, cứng cổ, chóng mặt hoặc tê yếu tay chân.",
        "precautions": [
            "Chườm ấm vùng cổ vai gáy để thư giãn cơ",
            "Thực hiện các bài tập giãn cơ cổ nhẹ nhàng, đúng tư thế",
            "Sử dụng thuốc giảm đau hoặc giãn cơ theo chỉ định bác sĩ",
            "Thăm khám chuyên khoa để đánh giá mức độ chèn ép dây thần kinh",
        ],
    },
    "Chicken pox": {
        "name_vi": "Bệnh thủy đậu",
        "description": "Bệnh truyền nhiễm cấp tính do virus Varicella-Zoster gây sốt, mệt mỏi và nổi mụn nước ngứa khắp cơ thể.",
        "precautions": [
            "Giữ vệ sinh da nhẹ nhàng, có thể tắm nước sạch pha dung dịch sát khuẩn nhẹ theo tư vấn y tế",
            "Ăn thức ăn mềm, dễ tiêu, uống nhiều nước và bổ sung vitamin",
            "Chủ động tiêm phòng vắc-xin thủy đậu cho người chưa có miễn dịch",
            "Cách ly tại nhà và tránh nơi đông người để hạn chế lây lan",
        ],
    },
    "Chronic cholestasis": {
        "name_vi": "Ứ mật mạn tính",
        "description": "Tình trạng dòng chảy của dịch mật từ gan xuống ruột bị cản trở kéo dài, gây vàng da, vàng mắt, ngứa da và nước tiểu sẫm màu.",
        "precautions": [
            "Tắm nước mát dịu nhẹ giúp giảm cảm giác ngứa da",
            "Điều trị triệu chứng ngứa theo đơn thuốc của bác sĩ",
            "Khám chuyên khoa Tiêu hóa – Gan mật để tìm nguyên nhân tắc mật",
            "Duy trì chế độ ăn thanh đạm, hạn chế chất béo động vật",
        ],
    },
    "Common Cold": {
        "name_vi": "Cảm lạnh thông thường",
        "description": "Nhiễm virus nhẹ ở đường hô hấp trên gây hắt hơi, sổ mũi, nghẹt mũi, đau rát họng và ho nhẹ.",
        "precautions": [
            "Bổ sung thực phẩm giàu vitamin C và uống nhiều nước ấm",
            "Xông hơi nhẹ bằng nước ấm để thông thoáng đường mũi họng",
            "Tránh đồ uống lạnh và giữ ấm vùng cổ ngực",
            "Nghỉ ngơi đầy đủ và theo dõi nhiệt độ cơ thể",
        ],
    },
    "Dengue": {
        "name_vi": "Sốt xuất huyết Dengue",
        "description": "Bệnh truyền nhiễm cấp tính do muỗi vằn truyền virus Dengue, đặc trưng bởi sốt cao đột ngột, đau đầu, đau sau hốc mắt, đau khớp và phát ban.",
        "precautions": [
            "Uống nhiều nước, oresol hoặc nước trái cây để bù nước và điện giải",
            "Tránh thức ăn nhiều dầu mỡ, cay nóng và không tự ý dùng Aspirin/Ibuprofen",
            "Ngủ màn, diệt lăng quăng và phòng tránh muỗi đốt",
            "Đến cơ sở y tế thăm khám ngay khi sốt cao kéo dài hoặc có dấu hiệu xuất huyết",
        ],
    },
    "Diabetes": {
        "name_vi": "Đái tháo đường (Tiểu đường)",
        "description": "Rối loạn chuyển hóa mạn tính khiến nồng độ đường trong máu tăng cao do thiếu hụt hoặc đề kháng insulin.",
        "precautions": [
            "Xây dựng chế độ ăn cân bằng, hạn chế đường và tinh bột tinh chế",
            "Duy trì vận động thể chất đều đặn ít nhất 30 phút mỗi ngày",
            "Đi khám chuyên khoa Nội tiết để theo dõi đường huyết và HbA1c định kỳ",
            "Tuân thủ phác đồ dùng thuốc và tái khám theo hướng dẫn bác sĩ",
        ],
    },
    "Dimorphic hemorrhoids(piles)": {
        "name_vi": "Bệnh trĩ hỗn hợp",
        "description": "Tình trạng giãn tĩnh mạch vùng hậu môn – trực tràng gồm cả trĩ nội và trĩ ngoại, gây đau rát và chảy máu khi đi đại tiện.",
        "precautions": [
            "Tránh đồ ăn cay nóng, nhiều dầu mỡ và chất kích thích",
            "Bổ sung nhiều chất xơ, rau xanh và uống đủ nước để tránh táo bón",
            "Ngâm rửa vùng hậu môn bằng nước ấm sạch giúp giảm đau rát",
            "Khám chuyên khoa Ngoại Tiêu hóa nếu chảy máu hoặc đau kéo dài",
        ],
    },
    "Drug Reaction": {
        "name_vi": "Phản ứng dị ứng thuốc",
        "description": "Phản ứng bất lợi của cơ thể khi sử dụng một loại thuốc nhất định, thường gây phát ban, ngứa, nóng rát hoặc khó chịu toàn thân.",
        "precautions": [
            "Ngừng ngay loại thuốc nghi ngờ gây phản ứng dị ứng",
            "Liên hệ bác sĩ để được đánh giá và đổi sang thuốc thay thế an toàn",
            "Ghi nhớ tên hoạt chất gây dị ứng để thông báo ở các lần khám sau",
            "Đến cơ sở y tế ngay nếu xuất hiện khó thở, sưng mặt hoặc nổi ban lan rộng",
        ],
    },
    "Fungal infection": {
        "name_vi": "Nhiễm nấm da",
        "description": "Bệnh lý da liễu do vi nấm phát triển trên bề mặt da gây ngứa, phát ban vòng, nốt sần hoặc mảng da đổi màu.",
        "precautions": [
            "Tắm rửa sạch sẽ và lau khô hoàn toàn các vùng da có nếp gấp",
            "Sử dụng xà phòng dịu nhẹ hoặc thuốc bôi kháng nấm theo chỉ định",
            "Giữ quần áo, khăn tắm khô ráo và không dùng chung đồ cá nhân",
            "Tránh gãi làm trầy xước da gây bội nhiễm vi khuẩn",
        ],
    },
    "GERD": {
        "name_vi": "Trào ngược dạ dày thực quản (GERD)",
        "description": "Tình trạng dịch axit từ dạ dày trào ngược lên thực quản thường xuyên, gây ợ chua, nóng rát sau xương ức và đau thượng vị.",
        "precautions": [
            "Hạn chế thức ăn nhiều dầu mỡ, đồ chiên rán và thực phẩm chua cay",
            "Không nằm ngay trong vòng 2–3 giờ sau khi ăn, nên kê cao đầu giường khi ngủ",
            "Chia nhỏ bữa ăn và duy trì vận động nhẹ nhàng hợp lý",
            "Khám chuyên khoa Tiêu hóa để được tư vấn thuốc trung hòa hoặc ức chế axit",
        ],
    },
    "Gastroenteritis": {
        "name_vi": "Viêm dạ dày ruột cấp",
        "description": "Tình trạng viêm nhiễm niêm mạc dạ dày và ruột do virus hoặc vi khuẩn gây nôn mửa, tiêu chảy, đau bụng và mất nước.",
        "precautions": [
            "Tạm ngưng ăn thức ăn cứng khi đang nôn nhiều, sau đó ăn cháo loãng dễ tiêu",
            "Uống từng ngụm nhỏ nước lọc hoặc dung dịch bù điện giải Oresol thường xuyên",
            "Nghỉ ngơi hoàn toàn để cơ thể phục hồi",
            "Đi khám ngay nếu có dấu hiệu mất nước nặng, sốt cao hoặc tiêu chảy kéo dài",
        ],
    },
    "Heart attack": {
        "name_vi": "Nhồi máu cơ tim (Đau tim)",
        "description": "Tình trạng cấp cứu nguy hiểm khi dòng máu nuôi cơ tim bị tắc nghẽn đột ngột, gây đau thắt ngực dữ dội, khó thở và vã mồ hôi.",
        "precautions": [
            "Gọi cấp cứu y tế (115) ngay lập tức khi có dấu hiệu đau thắt ngực cấp",
            "Nghỉ yên tuyệt đối ở tư thế nửa nằm nửa ngồi, giữ bình tĩnh",
            "Không tự lái xe đến bệnh viện, tuân thủ hướng dẫn của nhân viên cấp cứu",
            "Khám tim mạch định kỳ và kiểm soát huyết áp, mỡ máu sau điều trị",
        ],
    },
    "Hepatitis B": {
        "name_vi": "Viêm gan B",
        "description": "Bệnh nhiễm trùng gan do virus HBV gây ra, lây qua đường máu và tình dục, có thể diễn tiến thành viêm gan mạn hoặc xơ gan.",
        "precautions": [
            "Đi khám chuyên khoa Gan mật để xét nghiệm tải lượng virus và men gan",
            "Tiêm phòng vắc-xin viêm gan B cho người thân chưa có kháng thể",
            "Ăn uống lành mạnh, tránh hoàn toàn rượu bia và chất kích thích",
            "Sử dụng thuốc kháng virus đúng theo chỉ định của bác sĩ chuyên khoa",
        ],
    },
    "Hepatitis C": {
        "name_vi": "Viêm gan C",
        "description": "Bệnh viêm gan do virus HCV chủ yếu lây truyền qua đường máu, thường tiến triển âm thầm với biểu hiện mệt mỏi, vàng da và chán ăn.",
        "precautions": [
            "Thăm khám bác sĩ chuyên khoa để làm xét nghiệm chẩn đoán xác định",
            "Tránh tuyệt đối rượu bia và các thuốc có độc tính trên gan",
            "Không dùng chung vật dụng dễ dính máu như bàn chải, dao cạo, kim tiêm",
            "Tuân thủ đầy đủ phác đồ thuốc kháng virus trực tiếp theo chỉ định",
        ],
    },
    "Hepatitis D": {
        "name_vi": "Viêm gan D",
        "description": "Bệnh nhiễm trùng gan do virus HDV chỉ xảy ra ở người đã nhiễm virus viêm gan B, làm tăng nguy cơ tổn thương gan nặng.",
        "precautions": [
            "Khám chuyên khoa Gan mật để theo dõi sát chức năng gan",
            "Dùng thuốc điều trị theo đúng phác đồ của bác sĩ",
            "Duy trì chế độ dinh dưỡng cân bằng, hạn chế chất béo và tuyệt đối kiêng rượu",
            "Theo dõi định kỳ các dấu hiệu suy gan hoặc vàng da tăng nặng",
        ],
    },
    "Hepatitis E": {
        "name_vi": "Viêm gan E",
        "description": "Bệnh viêm gan cấp do virus HEV lây truyền chủ yếu qua nguồn nước và thực phẩm nhiễm bẩn, gây sốt, buồn nôn, vàng da và mệt mỏi.",
        "precautions": [
            "Ngừng hoàn toàn rượu bia và các chất gây hại cho gan",
            "Nghỉ ngơi đầy đủ, uống nhiều nước sạch và ăn thức ăn nấu chín kỹ",
            "Thăm khám bác sĩ để theo dõi men gan và diễn tiến bệnh",
            "Đảm bảo vệ sinh an toàn thực phẩm và rửa tay sạch bằng xà phòng",
        ],
    },
    "Hypertension": {
        "name_vi": "Tăng huyết áp",
        "description": "Tình trạng áp lực máu tác động lên thành động mạch tăng cao kéo dài, có thể gây đau đầu, chóng mặt và tăng nguy cơ đột quỵ, tim mạch.",
        "precautions": [
            "Thực hành thư giãn, hít thở sâu và kiểm soát căng thẳng tinh thần",
            "Giảm lượng muối trong khẩu phần ăn hằng ngày và hạn chế đồ ăn chế biến sẵn",
            "Ngủ đủ giấc và duy trì tập thể dục đều đặn vừa sức",
            "Đo huyết áp thường xuyên và dùng thuốc ổn định huyết áp theo đơn bác sĩ",
        ],
    },
    "Hyperthyroidism": {
        "name_vi": "Cường giáp",
        "description": "Tình trạng tuyến giáp sản xuất quá mức hormone tuyến giáp, gây nhịp tim nhanh, sụt cân, đổ mồ hôi nhiều, bứt rứt và dễ cáu gắt.",
        "precautions": [
            "Ăn uống đầy đủ dinh dưỡng, hạn chế thực phẩm quá giàu i-ốt nếu bác sĩ khuyến cáo",
            "Thư giãn tinh thần, tránh thức khuya và căng thẳng kéo dài",
            "Khám chuyên khoa Nội tiết để xét nghiệm hormone tuyến giáp (TSH, FT4)",
            "Sử dụng thuốc kháng giáp và tái khám định kỳ theo đúng chỉ định",
        ],
    },
    "Hypoglycemia": {
        "name_vi": "Hạ đường huyết",
        "description": "Tình trạng nồng độ đường trong máu tụt xuống mức quá thấp, gây run tay, vã mồ hôi, đói cồn cào, chóng mặt hoặc lú lẫn.",
        "precautions": [
            "Nghỉ ngơi ở tư thế an toàn ngay khi thấy choáng váng, run tay",
            "Bổ sung ngay đường hấp thu nhanh (nước đường, nước trái cây hoặc kẹo ngọt)",
            "Không bỏ bữa, chia nhỏ bữa ăn đều đặn trong ngày",
            "Đi khám bác sĩ để tìm nguyên nhân và điều chỉnh liều thuốc tiểu đường nếu đang dùng",
        ],
    },
    "Hypothyroidism": {
        "name_vi": "Suy giáp",
        "description": "Tình trạng tuyến giáp không sản xuất đủ hormone cần thiết cho cơ thể, gây mệt mỏi, tăng cân, lạnh tay chân, da khô và phù mặt.",
        "precautions": [
            "Giảm căng thẳng, ngủ đủ giấc và giữ ấm cơ thể",
            "Duy trì vận động thể chất nhẹ nhàng đều đặn để tăng chuyển hóa",
            "Ăn uống cân đối, giàu chất xơ và vi chất thiết yếu",
            "Khám chuyên khoa Nội tiết để xét nghiệm và bổ sung hormone tuyến giáp đúng liều",
        ],
    },
    "Impetigo": {
        "name_vi": "Bệnh chốc lở",
        "description": "Nhiễm trùng da nông do vi khuẩn rất dễ lây, đặc trưng bởi mụn nước vỡ ra tạo thành các vết loét đỏ quanh mũi miệng và đóng vảy vàng.",
        "precautions": [
            "Rửa nhẹ vùng da tổn thương bằng nước ấm sạch hằng ngày",
            "Sử dụng thuốc kháng sinh bôi hoặc uống đúng theo đơn bác sĩ",
            "Không tự ý cậy vảy mạnh tay; dùng khăn ẩm sạch thấm nhẹ để tránh lây lan",
            "Khám chuyên khoa Da liễu và giữ vệ sinh cá nhân, không dùng chung khăn mặt",
        ],
    },
    "Jaundice": {
        "name_vi": "Vàng da (Rối loạn gan mật)",
        "description": "Hiện tượng tích tụ sắc tố mật Bilirubin trong máu khiến da và củng mạc mắt chuyển màu vàng, thường báo hiệu bệnh lý gan, mật hoặc huyết học.",
        "precautions": [
            "Uống đủ nước sạch và bổ sung chế độ ăn thanh đạm, dễ tiêu",
            "Ăn nhiều rau xanh, trái cây tươi và hạn chế tối đa thực phẩm nhiều dầu mỡ",
            "Nghỉ ngơi hợp lý, tránh rượu bia và lao động quá sức",
            "Đi khám chuyên khoa Gan mật sớm để xét nghiệm tìm nguyên nhân gốc",
        ],
    },
    "Malaria": {
        "name_vi": "Bệnh sốt rét",
        "description": "Bệnh truyền nhiễm do ký sinh trùng Plasmodium lây qua vết đốt muỗi Anopheles, gây cơn sốt cao, rét run dữ dội, vã mồ hôi và buồn nôn.",
        "precautions": [
            "Đến ngay cơ sở y tế để xét nghiệm máu tìm ký sinh trùng sốt rét và điều trị sớm",
            "Không ăn thức ăn nhiều dầu mỡ, uống nhiều nước bù dịch",
            "Ngủ màn tẩm hóa chất, phát quang bụi rậm và phòng chống muỗi đốt",
            "Tuân thủ đủ liều thuốc đặc trị sốt rét theo hướng dẫn bác sĩ",
        ],
    },
    "Migraine": {
        "name_vi": "Đau nửa đầu (Migraine)",
        "description": "Chứng đau đầu nguyên phát gây cơn đau nhói theo nhịp mạch ở một bên đầu, thường kèm buồn nôn, rối loạn thị giác và nhạy cảm ánh sáng.",
        "precautions": [
            "Nghỉ ngơi trong phòng yên tĩnh, giảm ánh sáng và tiếng ồn khi lên cơn đau",
            "Giảm căng thẳng bằng thiền, hít thở sâu và ngủ đúng giờ",
            "Hạn chế thực phẩm dễ kích phát cơn đau như caffeine quá mức, rượu bia",
            "Khám chuyên khoa Thần kinh để được tư vấn thuốc cắt cơn và dự phòng phù hợp",
        ],
    },
    "Osteoarthristis": {
        "name_vi": "Thoái hóa khớp",
        "description": "Bệnh lý khớp mạn tính do lớp sụn khớp bị bào mòn theo thời gian, gây đau khớp gối, khớp háng và đau tăng khi đi lại.",
        "precautions": [
            "Bổ sung thực phẩm giàu canxi, vitamin D và giữ cân nặng hợp lý để giảm tải lên khớp",
            "Tập các môn ít áp lực lên khớp như đi bộ nhẹ, bơi lội hoặc đạp xe",
            "Chườm ấm hoặc mát kết hợp vật lý trị liệu theo tư vấn chuyên môn",
            "Khám chuyên khoa Cơ Xương Khớp để có phác đồ bảo vệ sụn khớp phù hợp",
        ],
    },
    "Paralysis (brain hemorrhage)": {
        "name_vi": "Liệt do xuất huyết não",
        "description": "Tình trạng cấp cứu thần kinh do vỡ mạch máu trong não gây yếu liệt một bên cơ thể, nói ngọng, đau đầu dữ dội và rối loạn tri giác.",
        "precautions": [
            "Gọi cấp cứu y tế (115) ngay lập tức nếu xuất hiện yếu liệt mặt, tay chân hoặc nói khó",
            "Đặt người bệnh nằm nghiêng an toàn, giữ thông thoáng đường thở trong lúc chờ cấp cứu",
            "Không tự ý cho uống thuốc hoặc ăn uống khi người bệnh có dấu hiệu rối loạn tri giác",
            "Thực hiện vật lý trị liệu phục hồi chức năng và kiểm soát huyết áp nghiêm ngặt sau cấp cứu",
        ],
    },
    "Peptic ulcer diseae": {
        "name_vi": "Loét dạ dày tá tràng",
        "description": "Vết loét hình thành trên lớp niêm mạc dạ dày hoặc tá tràng gây đau bụng âm ỉ, khó tiêu, buồn nôn và có nguy cơ xuất huyết tiêu hóa.",
        "precautions": [
            "Tránh thức ăn quá chua, cay nóng, đồ uống có cồn và cà phê lúc đói",
            "Ăn uống điều độ đúng giờ, ưu tiên thực phẩm mềm dễ tiêu hóa",
            "Không tự ý lạm dụng thuốc giảm đau kháng viêm (NSAIDs)",
            "Khám chuyên khoa Tiêu hóa để nội soi kiểm tra vi khuẩn HP và điều trị triệt để",
        ],
    },
    "Pneumonia": {
        "name_vi": "Viêm phổi",
        "description": "Nhiễm trùng nhu mô phổi do vi khuẩn, virus hoặc nấm gây sốt cao, ho có đờm màu gỉ sắt, đau tức ngực và khó thở.",
        "precautions": [
            "Đi khám bác sĩ sớm để chụp X-quang phổi và dùng kháng sinh đúng chỉ định nếu do vi khuẩn",
            "Nghỉ ngơi tuyệt đối, uống nhiều nước ấm giúp loãng đờm",
            "Giữ ấm cơ thể, tránh khói bụi và khói thuốc lá",
            "Tái khám đầy đủ và tiêm phòng vắc-xin cúm, phế cầu theo khuyến cáo y tế",
        ],
    },
    "Psoriasis": {
        "name_vi": "Bệnh vảy nến",
        "description": "Bệnh lý da mạn tính liên quan đến rối loạn miễn dịch khiến tế bào da tăng sinh nhanh, tạo mảng đỏ phủ vảy trắng bạc và tổn thương móng.",
        "precautions": [
            "Giữ ẩm da hằng ngày và rửa vùng da tổn thương bằng nước ấm dịu nhẹ",
            "Tránh gãi hoặc làm trầy xước vùng da có vảy để ngăn chảy máu và nhiễm trùng",
            "Tắm nước muối sinh lý loãng hoặc dưỡng ẩm theo tư vấn bác sĩ da liễu",
            "Thăm khám chuyên khoa Da liễu định kỳ và hạn chế căng thẳng tâm lý",
        ],
    },
    "Tuberculosis": {
        "name_vi": "Bệnh lao phổi",
        "description": "Bệnh truyền nhiễm do trực khuẩn lao gây ra, biểu hiện bằng ho kéo dài, ho ra máu, sốt nhẹ về chiều, đổ mồ hôi đêm và sụt cân.",
        "precautions": [
            "Đeo khẩu trang, che miệng khi ho hoặc hắt hơi để tránh lây lan qua giọt bắn",
            "Đi khám tại cơ sở y tế chuyên khoa Lao và Bệnh phổi để xét nghiệm đờm",
            "Tuân thủ tuyệt đối phác đồ thuốc kháng lao đủ thời gian, không tự ý bỏ thuốc",
            "Nghỉ ngơi, tăng cường dinh dưỡng và giữ phòng ở thông thoáng ánh nắng",
        ],
    },
    "Typhoid": {
        "name_vi": "Bệnh thương hàn",
        "description": "Nhiễm khuẩn đường tiêu hóa cấp tính do vi khuẩn Salmonella Typhi gây sốt cao kéo dài, đau bụng, táo bón hoặc tiêu chảy và vẻ mặt nhiễm độc.",
        "precautions": [
            "Ăn chín, uống sôi; ưu tiên thức ăn mềm lỏng, giàu dinh dưỡng",
            "Dùng kháng sinh đặc trị đúng theo chỉ định của bác sĩ chuyên khoa",
            "Rửa tay sạch bằng xà phòng trước khi ăn và sau khi đi vệ sinh",
            "Đi khám và theo dõi tại cơ sở y tế để phòng ngừa biến chứng tiêu hóa",
        ],
    },
    "Urinary tract infection": {
        "name_vi": "Nhiễm trùng đường tiết niệu",
        "description": "Nhiễm khuẩn xảy ra ở bàng quang, niệu đạo hoặc thận gây tiểu buốt, tiểu rắt liên tục, khó chịu bàng quang và nước tiểu có mùi hôi.",
        "precautions": [
            "Uống nhiều nước lọc mỗi ngày để hỗ trợ đào thải vi khuẩn qua đường tiểu",
            "Không nhịn tiểu và giữ vệ sinh vùng kín sạch sẽ, đúng cách",
            "Bổ sung thực phẩm giàu vitamin C, hạn chế đồ uống kích thích bàng quang",
            "Khám bác sĩ để xét nghiệm nước tiểu và sử dụng kháng sinh phù hợp",
        ],
    },
    "Varicose veins": {
        "name_vi": "Suy giãn tĩnh mạch chi dưới",
        "description": "Tình trạng van tĩnh mạch chân suy yếu khiến máu ứ đọng, gây nổi rõ tĩnh mạch bắp chân, phù chân, chuột rút và đau nhức khi đứng lâu.",
        "precautions": [
            "Kê cao chân khi nằm nghỉ để hỗ trợ tuần hoàn máu trở về tim",
            "Tránh đứng hoặc ngồi một tư thế quá lâu; nên đi lại nhẹ nhàng định kỳ",
            "Sử dụng tất y khoa áp lực theo tư vấn của bác sĩ chuyên khoa Mạch máu",
            "Duy trì cân nặng hợp lý và tập các bài vận động cổ chân nhẹ nhàng",
        ],
    },
    "hepatitis A": {
        "name_vi": "Viêm gan A",
        "description": "Bệnh viêm gan cấp tính do virus HAV lây qua đường tiêu hóa, gây sốt nhẹ, buồn nôn, đau bụng, vàng da và nước tiểu sẫm màu.",
        "precautions": [
            "Khám bác sĩ để theo dõi men gan và hướng dẫn chăm sóc phục hồi",
            "Rửa tay sạch thường xuyên, ăn chín uống sôi để tránh lây nhiễm",
            "Tránh thức ăn nhiều dầu mỡ, cay nóng và tuyệt đối không uống rượu bia",
            "Nghỉ ngơi đầy đủ và tiêm phòng vắc-xin viêm gan A để phòng bệnh chủ động",
        ],
    },
}

# Ánh xạ phụ cho các biến thể lỗi chính tả có thể đã được làm sạch khác nhau ở features.py
DISEASE_ALIASES = {
    "dimorphichemmorhoids(piles)": "Dimorphic hemorrhoids(piles)",
    "osteoarthritis": "Osteoarthristis",
    "pepticulcerdisease": "Peptic ulcer diseae",
    "(vertigo)paroxysmalpositionalvertigo": "(vertigo) Paroymsal  Positional Vertigo",
}


def main() -> None:
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    i18n_dir = project_root / "data" / "i18n"
    i18n_dir.mkdir(parents=True, exist_ok=True)

    # Đọc chính xác tên 131 cột triệu chứng và 41 tên bệnh từ dữ liệu đã xử lý
    actual_symptoms = pd.read_csv(
        processed_dir / "features_train_binary.csv", nrows=0
    ).columns.tolist()
    actual_diseases = [
        str(d)
        for d in np.load(processed_dir / "disease_class_names.npy", allow_pickle=True)
    ]

    # Tạo bảng tra cứu chuẩn hóa
    norm_symptoms_map = {normalize_key(k): v for k, v in RAW_SYMPTOMS_VI.items()}
    norm_diseases_map = {normalize_key(k): v for k, v in RAW_DISEASES_INFO_VI.items()}
    for alias_norm, target_key in DISEASE_ALIASES.items():
        norm_diseases_map[normalize_key(alias_norm)] = RAW_DISEASES_INFO_VI[target_key]

    # 1. Xây dựng symptoms_vi.json khớp 1-1 với features_train_binary.csv
    symptoms_vi_out = {}
    missing_symptoms = []
    for sym in actual_symptoms:
        vi_name = norm_symptoms_map.get(normalize_key(sym))
        if vi_name:
            symptoms_vi_out[sym] = vi_name
        else:
            symptoms_vi_out[sym] = sym.replace("_", " ").capitalize()
            missing_symptoms.append(sym)

    # 2. Xây dựng diseases_vi.json & medical_info_vi.json khớp 1-1 với disease_class_names.npy
    diseases_vi_out = {}
    medical_info_vi_out = {}
    missing_diseases = []
    for dis in actual_diseases:
        info = norm_diseases_map.get(normalize_key(dis))
        if info:
            diseases_vi_out[dis] = info["name_vi"]
            medical_info_vi_out[dis] = {
                "name_vi": info["name_vi"],
                "description": info["description"],
                "precautions": info["precautions"],
            }
        else:
            diseases_vi_out[dis] = dis
            medical_info_vi_out[dis] = {
                "name_vi": dis,
                "description": "Chưa có mô tả tiếng Việt.",
                "precautions": [],
            }
            missing_diseases.append(dis)

    # 3. Lưu 3 tệp JSON chuẩn UTF-8
    with open(i18n_dir / "symptoms_vi.json", "w", encoding="utf-8") as f:
        json.dump(symptoms_vi_out, f, ensure_ascii=False, indent=2)

    with open(i18n_dir / "diseases_vi.json", "w", encoding="utf-8") as f:
        json.dump(diseases_vi_out, f, ensure_ascii=False, indent=2)

    with open(i18n_dir / "medical_info_vi.json", "w", encoding="utf-8") as f:
        json.dump(medical_info_vi_out, f, ensure_ascii=False, indent=2)

    # 4. In báo cáo kiểm tra đối soát
    matched_s = len(actual_symptoms) - len(missing_symptoms)
    matched_d = len(actual_diseases) - len(missing_diseases)
    print(f"Triệu chứng khớp tiếng Việt: {matched_s}/{len(actual_symptoms)}")
    print(f"Loại bệnh khớp tiếng Việt:   {matched_d}/{len(actual_diseases)}")
    if missing_symptoms:
        print("Triệu chứng chưa khớp:", missing_symptoms)
    if missing_diseases:
        print("Bệnh chưa khớp:", missing_diseases)
    print(f"Đã xuất 3 tệp từ điển tiếng Việt vào: {i18n_dir}")


if __name__ == "__main__":
    main()