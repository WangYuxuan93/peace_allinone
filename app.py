import os
import json
import time
import random
import logging
import hashlib
import argparse
import traceback
import collections
from utils import api, prompt, vision, common
from modules import hierarchical_information_extraction, domain_knowledge_injection, prompt_enhanced_QA
from flask import Flask, jsonify, render_template, send_file, request, make_response, send_from_directory
from flask_cors import CORS
from werkzeug.serving import make_ssl_devcert

TMP_IMAGE_DIRECTORY = 'static/tmp_images'
UPLOAD_IMAGE_DIRECTORY = os.environ.get('UPLOAD_IMAGE_DIRECTORY', 'static/upload_images')
ALLOWED_EXTENSIONS = {'png', 'jpg'}
ACCESS_TOKEN = "1f63531631cec2bb0ac31ec12a96b34c"# md5 of b'geo-peace'

app = Flask(__name__, static_folder='static', template_folder="static")
CORS(app)
hie = hierarchical_information_extraction()
dki = domain_knowledge_injection()
peqa = prompt_enhanced_QA()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def jsonify_with_time(data, s):
    data["duration"] = round(time.time() - s, 3)
    return jsonify(data)

def check_access(request):
    auth_header = request.headers.get('Authorization', None)
    if auth_header and auth_header.startswith('Bearer '):
        token = auth_header.split(' ')[1]
        if token == ACCESS_TOKEN:
            return True
    return False

@app.route('/sample_image_list', methods=['POST'])
def sample_image_list():
    """
    input: null.
    output: image list.
    """
    try:
        s = time.time()
        #if not check_access(request):
        #    return jsonify_with_time({"errno": -1, "error": "access denied"}, s)

        image_names = os.listdir(TMP_IMAGE_DIRECTORY)
        image_paths = [os.path.join(TMP_IMAGE_DIRECTORY, image_name) for image_name in image_names]
        return jsonify_with_time({"errno": 0, "image_paths": image_paths}, s)
    except:
        traceback.print_exc()
        return jsonify_with_time({"errno": 1, "error": "unknown error"}, s)


@app.route('/sample_question_list', methods=['POST'])
def sample_question_list():
    """
    input: null.
    output: question list.
    """
    try:
        s = time.time()
        #if not check_access(request):
        #    return jsonify_with_time({"errno": -1, "error": "access denied"}, s)

        data = request.get_json()
        metadata = data.get('metadata', None)
        if not metadata:
            return jsonify_with_time({"errno": 4, "error": "Missing metadata"}, s)
        legends = sorted(list(metadata["legend"].values()), key=lambda legend: legend["area"], reverse=True)
        legends = list(filter(lambda legend: legend["color_hex"] not in ("#FFFFFF", "#000000",), legends))
        
        question_path = "static/sample_questions.jsonl"
        ability2task = collections.defaultdict(list)
        for line in open(question_path):
            question = json.loads(line)
            legend = random.choice(legends[:min(10, len(legends))])
            if "${rock_name}" in question["question"]:
                question["question"] = question["question"].replace("${rock_name}", legend["text"])
            if "${rock_color}" in question["question"]:
                question["question"] = question["question"].replace("${rock_color}", legend["color_hex"])
            ability2task[question["ability"]].append(question)
        questions = list()
        for tasks in ability2task.values():
            questions.append(random.choice(tasks))
        return jsonify_with_time({"errno": 0, "questions": questions}, s)
    except:
        traceback.print_exc()
        return jsonify_with_time({"errno": 1, "error": "unknown error"}, s)


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    input: image bytes.
    output: state.
    """
    try:
        s = time.time()
        #if not check_access(request):
        #    return jsonify_with_time({"errno": -1, "error": "access denied"}, s)

        if 'file' not in request.files:
            return jsonify_with_time({"errno": 2, "error": "missing file"}, s)

        file = request.files['file']
        image_name = file.filename
        if image_name == '':
            return jsonify_with_time({"errno": 2, "error": "missing file"}, s)
        
        if '.' not in image_name or image_name.rsplit('.', 1)[1].lower() not in ALLOWED_EXTENSIONS:
            return jsonify_with_time({"errno": 3, "error": "unsupported file extension"}, s)

        image_content = file.read()
        md5 = hashlib.md5(image_content).hexdigest()
        image_path = os.path.join(UPLOAD_IMAGE_DIRECTORY, md5 + ".png")
        open(image_path, "wb").write(image_content)
        return jsonify_with_time({"errno": 0, "image_path": image_path, "md5": md5}, s)
    except:
        traceback.print_exc()
        return jsonify_with_time({"errno": 1, "error": "unknown error"}, s)


@app.route('/digitalize', methods=['POST'])
def digitalize():
    """
    input: local image path.
    output: digitalized metadata.
    """
    try:
        s = time.time()
        #if not check_access(request):
        #    return jsonify_with_time({"errno": -1, "error": "access denied"}, s)

        data = request.get_json()
        image_path = data.get('image_path', None)
        if not image_path:
            return jsonify_with_time({"errno": 4, "error": "Not a valid image path provided"}, s)
        if not os.path.exists(image_path):
            return jsonify_with_time({"errno": 5, "error": "Image does not exist"}, s)
        
        # Hierarchical information extraction module.
        information = hie.digitalize(image_path)
        return jsonify_with_time({"errno": 0, "image_path": image_path, "metadata": information}, s)
    except:
        traceback.print_exc()
        return jsonify_with_time({"errno": 1, "error": "unknown error"}, s)


@app.route('/qa', methods=['POST'])
def qa():
    """
    input: local image path and question.
    output: answer.
    """
    try:
        s = time.time()
        #if not check_access(request):
        #    return jsonify_with_time({"errno": -1, "error": "access denied"}, s)

        data = request.get_json()
        image_path = data.get('image_path', None)
        if not image_path:
            resp = jsonify_with_time({"errno": 6, "error": "Not a valid image path provided"}, s)
            print (f"@@@@@@@ Response: {resp}")
            print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
            return resp
            #return jsonify_with_time({"errno": 6, "error": "Not a valid image path provided"}, s)
        question = data.get('question', None)
        if not question:
            resp = jsonify_with_time({"errno": 7, "error": "No question provided"}, s)
            print (f"@@@@@@@ Response: {resp}")
            print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
            return resp
            #return jsonify_with_time({"errno": 7, "error": "No question provided"}, s)
        mode = data.get("mode", None)
        if not mode:
            resp = jsonify_with_time({"errno": 8, "error": "No agent mode provided"}, s)
            print (f"@@@@@@@ Response: {resp}")
            print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
            return resp
            #return jsonify_with_time({"errno": 8, "error": "No agent mode provided"}, s)

        # Content filter.
        if common.rai_filter(question):
            resp = jsonify_with_time({"errno": 10, "error": "I can't help you with that."}, s)
            print (f"@@@@@@@ Response: {resp}")
            print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
            return resp
            #return jsonify_with_time({"errno": 10, "error": "I can't help you with that."}, s)

        try:
            # Hierarchical information extraction module.
            print (f"####### Image path: {image_path}")
            information = hie.digitalize(image_path)
            # Domain knowledge injection module.
            knowledge = dki.consult(question, information)
            # Prompt-enhanced QA module.
            print (f"####### Info: {information}")
            print (f"####### Knowledge: {knowledge}")
            print (f"####### Question: {question}")
            answer = peqa.answer(information, knowledge, True, image_path, question)
            print (f"####### Answer: {answer}")
            if answer is None:
                raise ValueError("PEACE pipeline returned None")
        except Exception as e:
            print("####### PEACE pipeline failed, fallback to QwenVL:", e)
            answer = peqa.answer(None, None, False, image_path, question)

        try:
            resp = jsonify_with_time({"errno": 0, "image_path": image_path, "question": question, "answer": answer.replace("\n\n", "\n")}, s)
        except Exception:
            print(f"@@@@@@@ Answer is invalid: {answer}")
            resp = jsonify_with_time({"errno": 9, "error": "answer is invalid", "answer": str(answer)}, s)
        print (f"@@@@@@@ Response: {resp}")
        print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
        return resp
        #return jsonify_with_time({"errno": 0, "image_path": image_path, "question": question, "answer": answer.replace("\n\n", "\n")}, s)
    except:
        traceback.print_exc()
        resp = jsonify_with_time({"errno": 1, "error": "unknown error"}, s)
        print (f"@@@@@@@ Response: {resp}")
        print ("@@@@@@@ Response body:", resp.get_data(as_text=True))
        return resp
        #return jsonify_with_time({"errno": 1, "error": "unknown error"}, s)

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)

@app.route('/', methods=['GET'])
def index():
    engine = request.args.get("engine", None)
    if engine == "gpt-4o":
        index_path = "index_gpt-4o.html"
    else:
        index_path = "index_peace.html"
    return render_template(index_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PEACE service.")
    parser.add_argument("--address", type=str, required=False, default="0.0.0.0", help="The address of service.")
    parser.add_argument("--port", type=int, required=False, default=5656, help="The port of service.")
    args = parser.parse_args()
    #make_ssl_devcert('./ssl', host='localhost')
    #context = ("ssl/ssl.crt", "ssl/ssl.key")
    #app.run(host=args.address, port=args.port, debug=False, ssl_context=context)
    app.run(host=args.address, port=args.port, debug=False)
