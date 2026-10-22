from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Any, Optional, DefaultDict


from utils import *




class TeacherAgent():
    def __init__(self, llm: VLLMClient, language = "zh"):
        if language == "zh":
            import prompt as prompt
        else:
            import prompt_en as prompt
        self.language = language
        self.prompt = prompt
        
        
        self.name = "teacher"
        self.system_prompt = self.prompt.teacher_prompt['system_prompt']
        self.llm = llm



    def respond(self, teacher_info: TeacherInfo, history: List[Tuple[str, str]]) -> str:
        self_is = "teacher"
        context_prompt = self.prompt.teacher_prompt['teacher_info'].format(
            question = teacher_info.question,
            answer = teacher_info.answer,
            solution = teacher_info.solution,
            difficulties = teacher_info.difficulties
        )
        
        # role specified prompt, role setting and context info
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": context_prompt}
        ]
        # 对于不同的角色, assistant都不同
        for speaker, content in history:
            if speaker == self_is:
                role = "assistant"  # we are the assistant when our past turns appear
            else:
                role = "user"       # the other party becomes user turns
            messages.append({"role": role, "content": content})

        response = self.llm.chat(messages)
        return response





