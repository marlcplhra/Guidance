import os
os.environ["http_proxy"] = "http://127.0.0.1:1239"
os.environ["https_proxy"] = "http://127.0.0.1:1239"
from typing import Tuple
import stanza
import re
import nltk
from nltk.corpus import wordnet as wn
import spacy
import os


class SemanticCategoryChecker:
    _nlp_zh = None
    _nlp_en = None
    _resources_ready = False
    
    @classmethod
    def _prepare_resources(cls):
        if cls._resources_ready:
            return
        resources_dir = os.path.join(os.path.dirname(__file__), "stanza_resources")
        processors = 'tokenize,pos,ner,depparse,lemma'
        
        nltk_data_dir = './nltk_data'
        if nltk_data_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_data_dir)

        try:
            nltk.data.find('corpora/wordnet')
            nltk.data.find('corpora/omw-1.4')
        except LookupError:
            nltk.download('wordnet', download_dir='./nltk_data')
            nltk.download('omw-1.4', download_dir='./nltk_data')

        if cls._nlp_zh is None:
            if not os.path.exists(os.path.join(resources_dir, 'zh-hans')):
                stanza.download('zh-hans', model_dir=resources_dir)
            cls._nlp_zh = stanza.Pipeline('zh', processors=processors, dir=resources_dir, logging_level='WARN', use_gpu=True, download_method=None)
            
        if cls._nlp_en is None:
            if not os.path.exists(os.path.join(resources_dir, 'en')):
                stanza.download('en', model_dir=resources_dir)
            cls._nlp_en = stanza.Pipeline('en', processors=processors, dir=resources_dir, logging_level='WARN', use_gpu=True, download_method=None)
            
        cls._resources_ready = True

    @staticmethod
    def _get_semantic_category(lemma, pos, lang='en'):
        if pos != 'NOUN':
            return {pos} 

        lang_code = 'cmn' if lang == 'zh' else 'eng'
        
        synsets = wn.synsets(lemma, pos=wn.NOUN, lang=lang_code)
        
        if not synsets:
            return {'NOUN.UNKNOWN'} 

        categories = set()
        for syn in synsets:
            categories.add(syn.lexname())
        
        return categories

    @classmethod
    def check_semantic_consistency(cls, draft: str, target: str) -> bool:
        cls._prepare_resources()
        
        lang = 'zh' if any(u'\u4e00' <= c <= u'\u9fa5' for c in draft) else 'en'
        nlp = cls._nlp_zh if lang == 'zh' else cls._nlp_en
        
        def get_head_info(text):
            doc = nlp(text)
            if not doc.sentences: return None
            sent = doc.sentences[0]
            root = next((w for w in sent.words if w.head == 0), sent.words[0])
            
            ner = "O"
            start, end = root.start_char, root.end_char
            for ent in sent.ents:
                if ent.start_char <= start and ent.end_char >= end:
                    ner = ent.type
                    break
            return root, ner

        head_a, ner_a = get_head_info(draft) or (None, None)
        head_b, ner_b = get_head_info(target) or (None, None)

        if not head_a or not head_b: return False

        print(f"Compare: '{head_a.text}'({head_a.lemma}) vs '{head_b.text}'({head_b.lemma})")

        if ner_a != 'O' and ner_b != 'O':
            # compatible = (ner_a == ner_b) or \
            #              ({ner_a, ner_b} <= {'ORG', 'MISC'}) or \
            #              ({ner_a, ner_b} <= {'GPE', 'LOC'})
            compatible = (ner_a == ner_b) or \
                         ({ner_a, ner_b} <= {'ORG', 'MISC'}) or \
                         ({ner_a, ner_b} <= {'GPE', 'LOC'}) or \
                         ({ner_a, ner_b} <= {'CARDINAL', 'PERCENT', 'QUANTITY', 'ORDINAL'})
            if not compatible:
                return False
            return True

        cats_a = cls._get_semantic_category(head_a.lemma, head_a.upos, lang)
        cats_b = cls._get_semantic_category(head_b.lemma, head_b.upos, lang)

        intersection = cats_a.intersection(cats_b)
        
        if intersection:
            return True
    
        if 'NOUN.UNKNOWN' in cats_a and 'NOUN.UNKNOWN' in cats_b:
             return True

        return False


class FastPrefixValidator:
    _nlp_zh = None
    _nlp_en = None
    _resources_ready = False
    
    STOP_WORDS = {
        'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 
        'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'it', 'this', 'that',
        '的', '了', '和', '是', '就', '都', '而', '及', '与', '着'
    }

    @classmethod
    def _load_spacy(cls):
        if cls._resources_ready:
            return
        # if lang == 'zh':
        if cls._nlp_zh is None:
            cls._nlp_zh = spacy.load("zh_core_web_sm", disable=["parser", "textcat"])
            # return cls._nlp_zh
        # else:
        if cls._nlp_en is None:
            cls._nlp_en = spacy.load("en_core_web_sm", disable=["parser", "textcat"])
            # return cls._nlp_en
        cls._resources_ready = True
        

    @classmethod
    def extract_features(cls, text, lang=None):
        if not text: return set(), set()
        
        if lang is None:
            lang = 'zh' if any(u'\u4e00' <= c <= u'\u9fa5' for c in text) else 'en'
        
        cls._load_spacy()
        nlp = cls._nlp_zh if lang == 'zh' else cls._nlp_en
        doc = nlp(text)

        entities = {ent.text.lower() for ent in doc.ents}
        
        keywords = set()
        for token in doc:
            if token.text.lower() in FastPrefixValidator.STOP_WORDS:
                continue
            if token.is_punct or token.is_space:
                continue
            # spaCy POS tags: NOUN, VERB, ADJ, PROPN
            if token.pos_ in {'NOUN', 'VERB', 'ADJ', 'PROPN'}:
                lemma = token.lemma_ if token.lemma_ else token.text
                keywords.add(lemma.lower())
                
        return entities, keywords

    @classmethod
    def fast_check(cls, model_features: tuple, ref_features: tuple, threshold: float = 0.5) -> tuple:
        mod_ents, mod_keys = model_features
        ref_ents, ref_keys = ref_features

        if mod_ents and ref_ents:
            if not mod_ents.intersection(ref_ents):
                return 0.0, False

        if not mod_keys or not ref_keys:
            return 0.0, False

        intersection = len(mod_keys.intersection(ref_keys))
        union = len(mod_keys.union(ref_keys))
        score = intersection / union
        
        return score, score >= threshold


def test2():
    # 一致性测试
    # print("\n--- Consistency Check ---")
    # print("Google vs Microsoft:", StanzaTokenTypeChecker.check_consistency("Google", "Microsoft")) # True
    # print("Google vs 2024:", StanzaTokenTypeChecker.check_consistency("Google", "2024"))       # False

    a = "25.89"
    b = "25.89%"
    res = SemanticCategoryChecker.check_semantic_consistency(a, b)
    # res = StanzaStrictValidator.check_strict_consistency(a, b)
    print(res)
    
    a = "an Austrian novelist,"
    b = "an Austrian novelist, librettist, poet, dramatist, narrator, and essayist"
    res = SemanticCategoryChecker.check_semantic_consistency(a, b)
    # res = StanzaStrictValidator.check_strict_consistency(a, b)
    print(res)
    
    a = "this and it's"
    b = "it most of all"
    res = SemanticCategoryChecker.check_semantic_consistency(a, b)
    # res = StanzaStrictValidator.check_strict_consistency(a, b)
    print(res)


if __name__ == "__main__":
    test2()

