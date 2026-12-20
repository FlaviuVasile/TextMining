import edu.stanford.nlp.pipeline.*;
import edu.stanford.nlp.ling.*;
import edu.stanford.nlp.util.*;
import java.util.*;
import java.nio.file.*;
class Tag {
 public static void main(String[] args) throws Exception {
    Properties props=new Properties();
    props.setProperty("annotators","tokenize,ssplit,pos");
    props.setProperty("threads","1");
    props.setProperty("pos.nthreads","1");
    StanfordCoreNLP pipeline=new StanfordCoreNLP(props);
    for(String file:args){
      long start=System.nanoTime();
      String raw=Files.readString(Path.of(file));
      Annotation document=new Annotation(raw);
      pipeline.annotate(document);
      for(CoreMap sentence:document.get(CoreAnnotations.SentencesAnnotation.class)){
        for(CoreLabel word:sentence.get(CoreAnnotations.TokensAnnotation.class)){
          System.out.println(raw.codePointCount(0,word.beginPosition())+" "+raw.codePointCount(0,word.endPosition())+" "+word.tag());
        }
        System.out.println();
      }
      System.out.println("END "+(System.nanoTime()-start)/1e9);
    }
 }
}
